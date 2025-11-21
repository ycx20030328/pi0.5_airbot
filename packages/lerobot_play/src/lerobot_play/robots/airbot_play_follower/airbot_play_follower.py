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

import airbot_hardware_py as ah
from .config_play_follower import AirbotPlayFollowerConfig
from ...utils import print_red

logger = logging.getLogger(__name__)


class AirbotPlayFollower(Robot):
    config_class = AirbotPlayFollowerConfig
    name = "airbot_play_follower"

    def __init__(self, config: AirbotPlayFollowerConfig):
        super().__init__(config)
        self.config = config

        self.can_port = self.config.can_port
        self.executor = ah.create_asio_executor(8)
        self.io_context = self.executor.get_io_context()

        self.arm = ah.Play.create(
            ah.MotorType.OD,
            ah.MotorType.OD,
            ah.MotorType.OD,
            ah.MotorType.DM,
            ah.MotorType.DM,
            ah.MotorType.DM,
            ah.EEFType.NA,
            ah.MotorType.NA,
        )
        self.eef = ah.EEF1.create(ah.EEFType.G2, ah.MotorType.DM)
        self.cameras = make_cameras_from_configs(config.cameras)
        for cam in self.cameras.values():
            cam.connect()
        self._is_connected = False

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    def connect(self) -> None:
        if self.is_connected:
            raise RuntimeError(f"{self} already connected")
        if not self.arm.init(self.io_context, self.can_port, 250):
            raise RuntimeError("Failed to initialize arm")
        if not self.eef.init(self.io_context, self.can_port, 250):
            raise RuntimeError("Failed to initialize eef")

        self.enable_motors()
        self.configure()
        self._is_connected = True

    def enable_motors(self) -> None:
        self.arm.enable()
        self.eef.enable()

    def disable_motors(self) -> None:
        self.arm.disable()
        self.eef.disable()

    def configure(self):
        self.arm.set_param("arm.control_mode", ah.MotorControlMode.PVT)
        self.eef.set_param("control_mode", ah.ParamValue(ah.ParamType.UINT32_LE, 4))

    def get_joint_pos(self):
        return self.arm.state().pos

    def get_eef_pos(self):
        return self.eef.state().pos

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {
            "joint1.pos": float,
            "joint2.pos": float,
            "joint3.pos": float,
            "joint4.pos": float,
            "joint5.pos": float,
            "joint6.pos": float,
            "eef.pos": float,
        }

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    @cached_property
    def action_features(self):
        return {
            "joint1.pos": float,
            "joint2.pos": float,
            "joint3.pos": float,
            "joint4.pos": float,
            "joint5.pos": float,
            "joint6.pos": float,
            "eef.pos": float,
        }

    def calibrate(self):
        pass

    def is_calibrated(self):
        pass

    def is_arm_arrive(self, arm_target, arm_pose, tolerance=0.02):
        """
        判断机械臂是否到达目标位置

        Args:
            arm_target: 目标位置，包含6个元素的列表或元组
            arm_pose: 当前姿态，包含6个元素的列表或元组
            tolerance: 容差阈值，默认为0.02

        Returns:
            bool: 如果所有关节角度都在容差范围内返回True，否则返回False
        """
        return all(
            abs(target - pose) <= tolerance
            for target, pose in zip(arm_target, arm_pose)
        )

    def is_eef_arrive(self, eef_target, eef_pose, tolerance=0.005):
        """
        判断末端执行器是否到达目标位置

        Args:
            eef_target: 目标位置
            eef_pose: 当前位置
            tolerance: 容差阈值，默认为0.001

        Returns:
            bool: 如果位置差在容差范围内返回True，否则返回False
        """
        return abs(eef_target[0] - eef_pose[0]) <= tolerance

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    def servo_joint_pos(self, joints: typing.List[float]):
        velocities = [0.6] * self.config.arm_joints_num
        effort = [10.0] * self.config.arm_joints_num
        return self.arm.pvt(joints, velocities, effort)

    def servo_eef_pos(self, pos):
        eef_cmd = ah.EEFCommand1()
        eef_cmd.pos = [pos]
        eef_cmd.vel = [1.0]
        eef_cmd.current_threshold = [8.0]
        self.eef.pvt(eef_cmd)

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Read arm position
        start = time.perf_counter()
        pos = self.get_joint_pos()
        pos_eef = self.get_eef_pos()
        obs_dict = {
            "joint1.pos": pos[0],
            "joint2.pos": pos[1],
            "joint3.pos": pos[2],
            "joint4.pos": pos[3],
            "joint5.pos": pos[4],
            "joint6.pos": pos[5],
            "eef.pos": pos_eef[0],
        }
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")

        # Capture images from cameras
        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.async_read()
            dt_ms = (time.perf_counter() - start) * 1e3
            # print_red(f"{self} read {cam_key}: {dt_ms:.1f}ms")

        return obs_dict

    def convert_action_format(self, action):

        # 检查是否是第二种格式（通过检查是否存在 .pos 后缀的键）
        is_second_format = any(".pos" in key for key in action.keys())

        if not is_second_format:
            # 已经是第一种格式，直接返回
            return action

        # 转换为第一种格式
        converted = {
            "joints": [],
            "eef": 0.0,
        }

        # 提取关节数据
        for i in range(1, 7):  # joint1 到 joint6
            key = f"joint{i}.pos"

            if key in action:
                converted["joints"].append(action[key])

        # 提取末端执行器数据
        if "eef.pos" in action:
            converted["eef"] = action["eef.pos"]

        return converted

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")

        action = self.convert_action_format(action)

        self.servo_joint_pos(action["joints"])
        self.servo_eef_pos(action["eef"])
        return {
            "joint1.pos": action["joints"][0],
            "joint2.pos": action["joints"][1],
            "joint3.pos": action["joints"][2],
            "joint4.pos": action["joints"][3],
            "joint5.pos": action["joints"][4],
            "joint6.pos": action["joints"][5],
            "eef.pos": action["eef"],
        }

    def return_zero(self):
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")

        joints = [0.0] * self.config.arm_joints_num
        velocities = [0.5] * self.config.arm_joints_num
        effort = [10.0] * self.config.arm_joints_num

        eef_cmd = ah.EEFCommand1()
        eef_cmd.pos = [0.0]
        eef_cmd.vel = [1.0]
        eef_cmd.current_threshold = [8.0]

        while True:
            if self.is_arm_arrive(joints, self.get_joint_pos()) and self.is_eef_arrive(
                eef_cmd.pos, self.get_eef_pos()
            ):
                break
            else:
                self.arm.pvt(joints, velocities, effort)
                self.eef.pvt(eef_cmd)

        return 1

    def reset_zero(self):
        self.return_zero()

    def stop_all(self):
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")

        arm_joints = self.arm.state().pos

        velocities = [0.0] * self.config.arm_joints_num
        self.arm.pvt(arm_joints, velocities)

        eef_state = self.eef.state()

        eef_cmd = ah.EEFCommand1()
        eef_cmd.pos = eef_state.pos
        eef_cmd.vel = [0.0]
        self.arm.pvt(eef_cmd)

        logger.warning("airbot play arms and eefs stopped immediately")

    def _safe_shutdown(self, timeout: float = 10.0):
        logger.info("Starting safe shutdown procedure...")
        self.disable_motors()
        self.arm.uninit()
        self.eef.uninit()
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
            self.eef.uninit()

        self._is_connected = False
        logger.info(f"{self} safely disconnected.")
