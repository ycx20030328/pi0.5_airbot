import logging
import time
import math
from functools import cached_property
import typing
from typing import Any, List
import numpy as np
from time import time_ns

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.robot import Robot
from lerobot.teleoperate import Teleoperator

import airbot_hardware_py as ah
from lerobot_play.teleoperators.airbot_replay.config_replay import AirbotReplayConfig

logger = logging.getLogger(__name__)


class AirbotReplay(Teleoperator):
    config_class = AirbotReplayConfig
    name = "airbot_replay"

    def __init__(self, config: AirbotReplayConfig):
        super().__init__(config)
        self.config = config

        self.can_port = self.config.can_port
        self.executor = ah.create_asio_executor(8)
        self.io_context = self.executor.get_io_context()

        self.arm = [
            ah.Motor.create(ah.MotorType.EC, 1),
            ah.Motor.create(ah.MotorType.EC, 2),
            ah.Motor.create(ah.MotorType.EC, 3),
            ah.Motor.create(ah.MotorType.EC, 4),
            ah.Motor.create(ah.MotorType.EC, 5),
            ah.Motor.create(ah.MotorType.EC, 6),
            ah.Motor.create(ah.MotorType.EC, 7),
        ]
        self.cameras = make_cameras_from_configs(config.cameras)
        self._is_connected = False

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    def connect(self) -> None:
        if self.is_connected:
            raise RuntimeError(f"{self} already connected")
        # if not self.arm.init(self.io_context, self.can_port, 500):
        #     raise RuntimeError("Failed to initialize arm")
        for motor in self.arm:
            motor.init(self.io_context, self.can_port, 500)

        self.enable_motors()
        self.configure()
        self._is_connected = True

    def enable_motors(self) -> None:
        for motor in self.arm:
            motor.enable()

    def disable_motors(self) -> None:
        for motor in self.arm:
            motor.disable()

    def configure(self):
        pass

    def action_features(self):
        pass

    def calibrate(self):
        pass

    def is_calibrated(self):
        pass

    def observation_features(self):
        pass

    def get_joint_pos(self):
        for motor in self.arm:
            motor.ping()
        num = 0
        pose = [0.0] * len(self.arm)
        for motor in self.arm:
            pose[num] = motor.state().pos
            num = num + 1
        return pose

    def get_action(self):
        action = self.get_joint_pos()
        action[6] = 0.0 + (action[6] - 0.01) / (-2.7 - 0.01) * (0.07 - 0.0)
        action[6] = max(0.0, min(0.07, action[6]))
        action_dict = {
            "joints": action[:6],  # 前6个元素作为关节
            "eef": action[6],  # 第7个元素作为末端执行器
        }
        return action_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        pass

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    def send_feedback(self, feedback: dict[str, float]) -> None:
        pass

    def stop_all(self):
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")
        logger.warning("airbot play arms and eefs stopped immediately")

    def _safe_shutdown(self, timeout: float = 10.0):
        logger.info("Starting safe shutdown procedure...")
        self.disable_motors()
        for motor in self.arm:
            motor.uninit()
        logger.info("Motors disabled and uninitialized")

    def disconnect(self):
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")
        try:
            self._safe_shutdown()
        except Exception as e:
            logger.error(f"Safe shutdown failed: {e}")
            self.disable_motors()
            for motor in self.arm:
                motor.uninit()

        self._is_connected = False
        logger.info(f"{self} safely disconnected.")


if __name__ == "__main__":
    config = AirbotReplayConfig()
    arm = AirbotReplay(config)
    arm.connect()

    now = time.time()
    while time.time() - now <= 10:
        print(arm.get_joint_pos())
        time.sleep(0.001)

    arm.disconnect()
