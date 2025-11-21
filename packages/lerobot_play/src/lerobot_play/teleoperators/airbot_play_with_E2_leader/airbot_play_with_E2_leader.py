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
from lerobot_play.teleoperators.airbot_play_with_E2_leader.config_play_with_E2_leader import (
    AirbotPlaywithE2LeaderConfig,
)

logger = logging.getLogger(__name__)


class AirbotplaywithE2Leader(Teleoperator):
    config_class = AirbotPlaywithE2LeaderConfig
    name = "airbot_play_with_E2_leader"

    def __init__(self, config: AirbotPlaywithE2LeaderConfig):
        super().__init__(config)
        self.config = config

        self.can_port = self.config.can_port
        self.executor = ah.create_asio_executor(8)
        self.io_context = self.executor.get_io_context()

        self.arm = ah.PlayWithEEF.create(
            ah.MotorType.OD,
            ah.MotorType.OD,
            ah.MotorType.OD,
            ah.MotorType.DM,
            ah.MotorType.DM,
            ah.MotorType.DM,
            ah.EEFType.E2,
            ah.MotorType.OD,
        )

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

    def is_arm_arrive(self, arm_target, arm_pose, tolerance=0.02):
        return all(
            abs(target - pose) <= tolerance
            for target, pose in zip(arm_target, arm_pose)
        )

    def connect(self) -> None:
        if self.is_connected:
            raise RuntimeError(f"{self} already connected")
        if not self.arm.init(self.io_context, self.can_port, 250):
            raise RuntimeError("Failed to initialize play with E2")

        self.enable_motors()
        self.configure()
        self._is_connected = True

    def enable_motors(self) -> None:
        self.arm.enable()

    def disable_motors(self) -> None:
        self.arm.disable()

    def configure(self):
        self.arm.set_param("arm.control_mode", ah.MotorControlMode.MIT)
        self.arm.set_param("eef.e2.mode", ah.ParamValue(ah.ParamType.UINT32_LE, 4))

    def action_features(self):
        pass

    def calibrate(self):
        pass

    def is_calibrated(self):
        pass

    def observation_features(self):
        pass

    def get_joint_pos(self):
        pose = self.arm.state().pos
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

    def free_drive(self):
        self.arm.mit(
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        )

    def return_zero(self):
        self.arm.set_param("arm.control_mode", ah.MotorControlMode.PVT)
        velocities = [0.3] * self.config.arm_joints_num
        effort = [10.0] * self.config.arm_joints_num
        pos = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        while not self.is_arm_arrive(pos, self.get_joint_pos()):
            self.arm.pvt(pos, velocities, effort)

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
        self.arm.uninit()
        logger.info("Motors disabled and uninitialized")

    def disconnect(self):
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")
        try:
            self._safe_shutdown()
        except Exception as e:
            logger.error(f"Safe shutdown failed: {e}")
            self.disable_motors()
            self.arm.uninit()

        self._is_connected = False
        logger.info(f"{self} safely disconnected.")


if __name__ == "__main__":
    # config = AirbotPlaywithE2LeaderConfig()
    # arm = AirbotplaywithE2Leader(config)
    teleop_config = AirbotPlaywithE2LeaderConfig(
        can_port="can0",
        id="Play_with_E2_leader",
    )
    arm = AirbotplaywithE2Leader(teleop_config)
    arm.connect()

    now = time.time()
    while time.time() - now <= 20:
        if arm.arm.state().is_valid:
            print(arm.get_joint_pos())
        else:
            print("arm pos is not valid")

        arm.free_drive()

        time.sleep(0.01)

    arm.disconnect()
