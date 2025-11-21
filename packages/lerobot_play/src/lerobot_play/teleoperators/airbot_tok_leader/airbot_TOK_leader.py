# import sys
# import os

# project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# sys.path.insert(0, project_root)

import logging
import time
import typing
from typing import Any, List
import numpy as np
from time import time_ns

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.errors import DeviceNotConnectedError
from lerobot.teleoperate import Teleoperator

import airbot_hardware_py as ah
from lerobot_play.teleoperators.airbot_tok_leader.config_TOK_leader import (
    AirbotTOKLeaderConfig,
)

logger = logging.getLogger(__name__)


class AirbotTOKLeader(Teleoperator):
    config_class = AirbotTOKLeaderConfig
    name = "airbot_TOK_leader"

    def __init__(self, config: AirbotTOKLeaderConfig):
        super().__init__(config)
        self.config = config

        self.left_arm_port = self.config.left_arm_port
        self.right_arm_port = self.config.right_arm_port

        self.executor_left = ah.create_asio_executor(8)
        self.executor_right = ah.create_asio_executor(8)

        self.io_context_left = self.executor_left.get_io_context()
        self.io_context_right = self.executor_right.get_io_context()

        self.left_arm = [
            ah.Motor.create(ah.MotorType.EC, 1),
            ah.Motor.create(ah.MotorType.EC, 2),
            ah.Motor.create(ah.MotorType.EC, 3),
            ah.Motor.create(ah.MotorType.EC, 4),
            ah.Motor.create(ah.MotorType.EC, 5),
            ah.Motor.create(ah.MotorType.EC, 6),
            ah.Motor.create(ah.MotorType.EC, 7),
        ]
        self.right_arm = [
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
        for motor in self.left_arm:
            motor.init(self.io_context_left, self.left_arm_port, 500)
        for motor in self.right_arm:
            motor.init(self.io_context_right, self.right_arm_port, 500)

        self.enable_motors()
        self.configure()
        self._is_connected = True

    def enable_motors(self) -> None:
        for motor in self.left_arm:
            motor.enable()
        for motor in self.right_arm:
            motor.enable()

    def disable_motors(self) -> None:
        for motor in self.left_arm:
            motor.disable()
        for motor in self.right_arm:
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
        for motor in self.left_arm:
            motor.ping()
        for motor in self.right_arm:
            motor.ping()
        num = 0
        pose = [[0.0] * len(self.left_arm), [0.0] * len(self.right_arm)]
        for motor in self.left_arm:
            pose[0][num] = motor.state().pos
            num = num + 1

        num = 0
        for motor in self.right_arm:
            pose[1][num] = motor.state().pos
            num = num + 1
        return pose

    def get_is_valid(self):
        for motor in self.left_arm:
            motor.ping()
        for motor in self.right_arm:
            motor.ping()
        num = 0
        valid = [[False] * len(self.left_arm), [False] * len(self.right_arm)]
        for motor in self.left_arm:
            valid[0][num] = motor.state().is_valid
            num = num + 1

        num = 0
        for motor in self.right_arm:
            valid[1][num] = motor.state().is_valid
            num = num + 1
        return all(all(sublist) for sublist in valid)

    def get_action(self):
        action = self.get_joint_pos()

        action[0][6] = 0.0 + (action[0][6] - 0.01) / (-2.7 - 0.01) * (0.07 - 0.0)
        action[0][6] = max(0.0, min(0.07, action[0][6]))
        action[1][6] = 0.0 + (action[1][6] - 0.01) / (-2.7 - 0.01) * (0.07 - 0.0)
        action[1][6] = max(0.0, min(0.07, action[1][6]))
        action_dict = {
            "left_joints": action[0][:6],
            "right_joints": action[1][:6],
            "left_eef": action[0][6],
            "right_eef": action[1][6],
        }
        return action_dict

    def get_eef_pos(self):
        pass

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        pass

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

        for motor in self.left_arm:
            motor.uninit()
        for motor in self.right_arm:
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
            for motor in self.left_arm:
                motor.uninit()
            for motor in self.right_arm:
                motor.uninit()

        self._is_connected = False
        logger.info(f"{self} safely disconnected.")


if __name__ == "__main__":
    # config = AirbotPTKLeaderConfig()
    # arm = AirbotPTKLeader(config)
    teleop_config = AirbotTOKLeaderConfig(
        left_arm_port="can2",
        right_arm_port="can3",
        id="PTK_leader",
    )
    arm = AirbotTOKLeader(teleop_config)
    arm.connect()

    now = time.time()
    while time.time() - now <= 10:
        if arm.get_is_valid():
            print(arm.get_joint_pos())
        else:
            print("is not valid")
        time.sleep(1)

    arm.disconnect()
