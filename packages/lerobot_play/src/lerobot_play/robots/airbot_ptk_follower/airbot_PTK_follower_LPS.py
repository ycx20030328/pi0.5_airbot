import logging
from re import T
import threading
import time
import math
from functools import cached_property
import typing
from typing import Any, List
import numpy as np
from time import time_ns

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.errors import DeviceNotConnectedError
from lerobot.robots.robot import Robot

import airbot_hardware_py as ah
from .lpf import OnlineVariableStepLPF
from .config_PTK_follower import AirbotPTKFollowerConfig


import matplotlib.pyplot as plt
import pandas as pd
from collections import deque

logger = logging.getLogger(__name__)


class AirbotPTKFollowerLPS(Robot):
    config_class = AirbotPTKFollowerConfig
    name = "airbot_PTK_follower"

    def __init__(self, config: AirbotPTKFollowerConfig):
        super().__init__(config)
        self.config = config

        self.left_arm_port = self.config.left_arm_port
        self.right_arm_port = self.config.right_arm_port

        self.executor_left = ah.create_asio_executor(8)
        self.executor_right = ah.create_asio_executor(8)

        self.io_context_left = self.executor_left.get_io_context()
        self.io_context_right = self.executor_right.get_io_context()

        self.left_arm = ah.Play.create(
            ah.MotorType.OD,
            ah.MotorType.OD,
            ah.MotorType.OD,
            ah.MotorType.DM,
            ah.MotorType.DM,
            ah.MotorType.DM,
            ah.EEFType.NA,
            ah.MotorType.NA,
        )
        self.right_arm = ah.Play.create(
            ah.MotorType.OD,
            ah.MotorType.OD,
            ah.MotorType.OD,
            ah.MotorType.DM,
            ah.MotorType.DM,
            ah.MotorType.DM,
            ah.EEFType.NA,
            ah.MotorType.NA,
        )

        self.left_eef = ah.EEF1.create(ah.EEFType.G2, ah.MotorType.DM)
        self.right_eef = ah.EEF1.create(ah.EEFType.G2, ah.MotorType.DM)

        self.lpfs_left = [
            OnlineVariableStepLPF(fc=100, kp=10, kd=0.2, v_max=5000, a_max=100)
            for _ in range(6)
        ]
        self.lpfs_right = [
            OnlineVariableStepLPF(fc=100, kp=10, kd=0.2, v_max=5000, a_max=100)
            for _ in range(6)
        ]

        self.cameras = make_cameras_from_configs(config.cameras)

        for cam in self.cameras.values():
            cam.connect()

        self._is_connected = False
        self._servo_thread: threading.Thread | None = None
        self._servo_event = threading.Event()
        self._servo_loop_rate_hz = 200
        self._last_left_cmd = [0.0] * self.config.arm_joints_num
        self._last_right_cmd = [0.0] * self.config.arm_joints_num

        # 记录
        self._model_commands = []  # 模型命令
        self._filter_commands = []  # 滤波命令
        self._recording = True
        self._record_start_time = 0
        


    #记录关节数据
    def start_recording(self):
        self._model_commands.clear()
        self._filter_commands.clear()
        self._recording = True
        self._record_start_time = time.time()
        logger.info("开始记录关节数据...")
    
    def stop_recording(self):
        """停止记录数据"""
        self._recording = False
        logger.info(f"停止记录，模型命令: {len(self._model_commands)} 个，滤波命令: {len(self._filter_commands)} 个")

    def get_recorded_data(self):
        """获取记录的数据"""
        return list(self._data_buffer)

    def get_aligned_data(self):
        """获取时间对齐的数据"""
        if not self._model_commands or not self._filter_commands:
            return [], []
        
        # 创建时间对齐的数据
        aligned_model = []
        aligned_filter = []
        
        # 找到共同的时间范围
        model_times = [cmd['timestamp'] for cmd in self._model_commands]
        filter_times = [cmd['timestamp'] for cmd in self._filter_commands]
        
        start_time = max(model_times[0], filter_times[0])
        end_time = min(model_times[-1], filter_times[-1])
        
        # 对每个模型命令时间点，找到最近的滤波命令
        for model_cmd in self._model_commands:
            if start_time <= model_cmd['timestamp'] <= end_time:
                # 找到时间最接近的滤波命令
                closest_filter = min(
                    self._filter_commands,
                    key=lambda x: abs(x['timestamp'] - model_cmd['timestamp'])
                )
                
                # 检查时间差是否在合理范围内（例如50ms）
                if abs(closest_filter['timestamp'] - model_cmd['timestamp']) < 0.05:
                    aligned_model.append(model_cmd)
                    aligned_filter.append(closest_filter)
        
        return aligned_model, aligned_filter

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    def connect(self) -> None:
        if self.is_connected:
            raise RuntimeError(f"{self} already connected")

        if not self.left_arm.init(self.io_context_left, self.left_arm_port, 250):
            raise RuntimeError("Failed to initialize left arm")
        if not self.right_arm.init(self.io_context_right, self.right_arm_port, 250):
            raise RuntimeError("Failed to initialize right arm")

        if not self.left_eef.init(self.io_context_left, self.left_arm_port, 250):
            raise RuntimeError("Failed to initialize left eef")
        if not self.right_eef.init(self.io_context_right, self.right_arm_port, 250):
            raise RuntimeError("Failed to initialize right eef")

        self.enable_motors()
        self.configure()
        self._is_connected = True
        self._initialize_lpf_state()
        self._start_servo_loop()

    def enable_motors(self) -> None:
        self.left_arm.enable()
        self.right_arm.enable()
        self.left_eef.enable()
        self.right_eef.enable()

    def disable_motors(self) -> None:
        self.left_arm.disable()
        self.right_arm.disable()
        self.left_eef.disable()
        self.right_eef.disable()

    def configure(self):
        self.left_arm.set_param("arm.control_mode", ah.MotorControlMode.PVT)
        self.right_arm.set_param("arm.control_mode", ah.MotorControlMode.PVT)
        self.left_eef.set_param(
            "control_mode", ah.ParamValue(ah.ParamType.UINT32_LE, 4)
        )
        self.right_eef.set_param(
            "control_mode", ah.ParamValue(ah.ParamType.UINT32_LE, 4)
        )

    def get_joint_pos(self):
        return [self.left_arm.state().pos, self.right_arm.state().pos]

    def get_eef_pos(self):
        return [self.left_eef.state().pos, self.right_eef.state().pos]

    def _initialize_lpf_state(self):
        now = time.time()
        joints = self.get_joint_pos()
        for i in range(self.config.arm_joints_num):
            self.lpfs_left[i].update(now, joints[0][i])
            self.lpfs_right[i].update(now, joints[1][i])
            self._last_left_cmd[i] = joints[0][i]
            self._last_right_cmd[i] = joints[1][i]

    def _start_servo_loop(self):
        if self._servo_thread and self._servo_thread.is_alive():
            return
        self._servo_event.set()
        self._servo_thread = threading.Thread(
            target=self._run_servo_loop,
            name="airbot_ptk_servo_loop",
            daemon=True,
        )
        self._servo_thread.start()

    def _stop_servo_loop(self):
        if self._servo_thread and self._servo_thread.is_alive():
            self._servo_event.clear()
            self._servo_thread.join()
            self._servo_thread = None

    def _restart_servo_loop(self):
        if not self.is_connected:
            return
        self._initialize_lpf_state()
        self._start_servo_loop()

    def _run_servo_loop(self):
        period = 1.0 / self._servo_loop_rate_hz
        loop_count = 0
        start_time = time.time()
        while self._servo_event.is_set():
            loop_start = time.time()
            loop_count +=1

            now = time.time()
            filtered_right = []
            filtered_left = []
            for i in range(self.config.arm_joints_num):
                self._last_left_cmd[i] = self.lpfs_left[i].sample(now)
                self._last_right_cmd[i] = self.lpfs_right[i].sample(now)
                filtered_left.append(self._last_left_cmd[i])
                filtered_right.append(self._last_right_cmd[i])

                        
            # 记录滤波后的动作
            if self._recording:
                record_time = now - self._record_start_time
                record_entry = {
                    'timestamp': record_time,
                    'left_joints': filtered_left.copy(),
                    'right_joints': filtered_right.copy(),
                    'left_eef': 0.0,
                    'right_eef': 0.0
                }
                self._filter_commands.append(record_entry)
            try:
                self.servo_left_joint_pos(self._last_left_cmd)
                self.servo_right_joint_pos(self._last_right_cmd)
            except Exception as exc:
                logger.error(f"{self} servo loop error: {exc}")


            # 计算实际耗时
            loop_duration = time.time() - loop_start
            sleep_time = period - loop_duration

            if loop_count % 200 == 0:
                elapsed = time.time() - start_time
                actual_freq = loop_count / elapsed
                logger.info(f"Servo loop - 目标频率: {self._servo_loop_rate_hz}Hz, "
                        f"实际频率: {actual_freq:.2f}Hz, "
                        f"循环耗时: {loop_duration*1000:.2f}ms, "
                        f"睡眠时间: {sleep_time*1000:.2f}ms")

            #time.sleep(period)

            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                logger.warning(f"Servo loop落后: {-sleep_time*1000:.2f}ms")

    def _pause_servo_loop_if_running(self) -> bool:
        if self._servo_thread and self._servo_thread.is_alive():
            self._stop_servo_loop()
            return True
        return False

    def update_left_joints(self, joints: typing.List[float]):
        if len(joints) != self.config.arm_joints_num:
            raise ValueError("left_joints must have 6 elements")
        now = time.time()
        for i in range(self.config.arm_joints_num):
            self.lpfs_left[i].update(now, joints[i])

    def update_right_joints(self, joints: typing.List[float]):
        if len(joints) != self.config.arm_joints_num:
            raise ValueError("right_joints must have 6 elements")
        now = time.time()
        for i in range(self.config.arm_joints_num):
            self.lpfs_right[i].update(now, joints[i])

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {
            "left_joint1.pos": float,
            "left_joint2.pos": float,
            "left_joint3.pos": float,
            "left_joint4.pos": float,
            "left_joint5.pos": float,
            "left_joint6.pos": float,
            "left_eef.pos": float,
            "right_joint1.pos": float,
            "right_joint2.pos": float,
            "right_joint3.pos": float,
            "right_joint4.pos": float,
            "right_joint5.pos": float,
            "right_joint6.pos": float,
            "right_eef.pos": float,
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
            "left_joint1.pos": float,
            "left_joint2.pos": float,
            "left_joint3.pos": float,
            "left_joint4.pos": float,
            "left_joint5.pos": float,
            "left_joint6.pos": float,
            "left_eef.pos": float,
            "right_joint1.pos": float,
            "right_joint2.pos": float,
            "right_joint3.pos": float,
            "right_joint4.pos": float,
            "right_joint5.pos": float,
            "right_joint6.pos": float,
            "right_eef.pos": float,
        }

    def calibrate(self):
        pass

    def is_calibrated(self):
        pass

    def is_arm_arrive(self, arm_target, arm_pose, tolerance=0.02):
        return all(
            abs(target - pose) <= tolerance
            for target, pose in zip(arm_target, arm_pose)
        )

    def is_eef_arrive(self, eef_target, eef_pose, tolerance=0.005):
        return abs(eef_target[0] - eef_pose[0]) <= tolerance

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    def servo_left_joint_pos(self, joints: typing.List[float]):
        velocities = [0.6] * self.config.arm_joints_num
        effort = [8.0] * self.config.arm_joints_num
        return self.left_arm.pvt(joints, velocities, effort)

    def servo_right_joint_pos(self, joints: typing.List[float]):
        velocities = [0.6] * self.config.arm_joints_num
        effort = [8.0] * self.config.arm_joints_num
        return self.right_arm.pvt(joints, velocities, effort)

    def servo_left_eef_pos(self, pos):
        eef_cmd = ah.EEFCommand1()
        eef_cmd.pos = [pos]
        eef_cmd.vel = [1.0]
        eef_cmd.current_threshold = [4.0]
        self.left_eef.pvt(eef_cmd)

    def servo_right_eef_pos(self, pos):
        eef_cmd = ah.EEFCommand1()
        eef_cmd.pos = [pos]
        eef_cmd.vel = [1.0]
        eef_cmd.current_threshold = [4.0]
        self.right_eef.pvt(eef_cmd)

    def reset_init(self):
        loop_was_running = self._pause_servo_loop_if_running()
        pos = [
            [0.8706, -0.7045, 1.0917, -1.4579, 1.6576, 1.4427],
            [-0.8242, -0.8763, 1.2720, 1.5322, -1.7600, -1.5099],
        ]
        velocities = [0.4] * self.config.arm_joints_num
        effort = [10.0] * self.config.arm_joints_num
        while True:
            left_arm_arrived = self.is_arm_arrive(pos[0], self.get_joint_pos()[0], 0.02)
            right_arm_arrived = self.is_arm_arrive(
                pos[1], self.get_joint_pos()[1], 0.02
            )
            if left_arm_arrived and right_arm_arrived:
                break
            else:
                self.left_arm.pvt(pos[0][:6], velocities, effort)
                self.right_arm.pvt(pos[1][:6], velocities, effort)
            time.sleep(0.004)
            # print(velocities)
        if loop_was_running:
            self._restart_servo_loop()

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Read arm position
        start = time.perf_counter()

        pos = self.get_joint_pos()
        pos_eef = self.get_eef_pos()
        obs_dict = {
            "left_joint1.pos": pos[0][0],
            "left_joint2.pos": pos[0][1],
            "left_joint3.pos": pos[0][2],
            "left_joint4.pos": pos[0][3],
            "left_joint5.pos": pos[0][4],
            "left_joint6.pos": pos[0][5],
            "left_eef.pos": pos_eef[0][0],
            "right_joint1.pos": pos[1][0],
            "right_joint2.pos": pos[1][1],
            "right_joint3.pos": pos[1][2],
            "right_joint4.pos": pos[1][3],
            "right_joint5.pos": pos[1][4],
            "right_joint6.pos": pos[1][5],
            "right_eef.pos": pos_eef[1][0],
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
        """
        将第二种格式的 action 转换为第一种格式

        第一种格式:
        {
            'left_joints': [j1, j2, j3, j4, j5, j6],
            'left_eef': eef_value,
            'right_joints': [j1, j2, j3, j4, j5, j6],
            'right_eef': eef_value
        }

        第二种格式:
        {
            'left_joint1.pos': value,
            'left_joint2.pos': value,
            ...,
            'left_eef.pos': value,
            ...
        }
        """

        # 检查是否是第二种格式（通过检查是否存在 .pos 后缀的键）
        is_second_format = any(".pos" in key for key in action.keys())

        if not is_second_format:
            # 已经是第一种格式，直接返回
            return action

        # 转换为第一种格式
        converted = {
            "left_joints": [],
            "left_eef": 0.0,
            "right_joints": [],
            "right_eef": 0.0,
        }

        # 提取关节数据
        for i in range(1, 7):  # joint1 到 joint6
            left_key = f"left_joint{i}.pos"
            right_key = f"right_joint{i}.pos"

            if left_key in action:
                converted["left_joints"].append(action[left_key])
            if right_key in action:
                converted["right_joints"].append(action[right_key])

        # 提取末端执行器数据
        if "left_eef.pos" in action:
            converted["left_eef"] = action["left_eef.pos"]
        if "right_eef.pos" in action:
            converted["right_eef"] = action["right_eef.pos"]

        return converted

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")

        action = self.convert_action_format(action)


        # 记录模型发送的原始动作
        if self._recording:
            record_time = time.time() - self._record_start_time
            record_entry = {
                    'timestamp': record_time,
                    'left_joints': action["left_joints"].copy(),
                    'right_joints': action["right_joints"].copy(),
                    'left_eef': action["left_eef"],
                    'right_eef': action["right_eef"]
                }
            self._model_commands.append(record_entry)



        self.update_left_joints(action["left_joints"])
        self.servo_left_eef_pos(action["left_eef"])

        self.update_right_joints(action["right_joints"])
        self.servo_right_eef_pos(action["right_eef"])

        return {
            "left_joint1.pos": action["left_joints"][0],
            "left_joint2.pos": action["left_joints"][1],
            "left_joint3.pos": action["left_joints"][2],
            "left_joint4.pos": action["left_joints"][3],
            "left_joint5.pos": action["left_joints"][4],
            "left_joint6.pos": action["left_joints"][5],
            "left_eef.pos": action["left_eef"],
            "right_joint1.pos": action["right_joints"][0],
            "right_joint2.pos": action["right_joints"][1],
            "right_joint3.pos": action["right_joints"][2],
            "right_joint4.pos": action["right_joints"][3],
            "right_joint5.pos": action["right_joints"][4],
            "right_joint6.pos": action["right_joints"][5],
            "right_eef.pos": action["right_eef"],
        }

    def return_zero(self):
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")

        loop_was_running = self._pause_servo_loop_if_running()
        joints = [0.0] * self.config.arm_joints_num
        velocities = [0.8] * self.config.arm_joints_num
        effort = [10.0] * self.config.arm_joints_num

        eef_cmd = ah.EEFCommand1()
        eef_cmd.pos = [0.0]
        eef_cmd.vel = [1.0]
        eef_cmd.current_threshold = [8.0]

        while True:
            left_arm_arrived = self.is_arm_arrive(joints, self.get_joint_pos()[0])
            left_eef_arrived = self.is_eef_arrive(eef_cmd.pos, self.get_eef_pos()[0])
            right_arm_arrived = self.is_arm_arrive(joints, self.get_joint_pos()[1])
            right_eef_arrived = self.is_eef_arrive(eef_cmd.pos, self.get_eef_pos()[1])

            if (
                left_arm_arrived
                and left_eef_arrived
                and right_arm_arrived
                and right_eef_arrived
            ):
                break
            else:
                self.left_arm.pvt(joints, velocities, effort)
                self.right_arm.pvt(joints, velocities, effort)
                self.left_eef.pvt(eef_cmd)
                self.right_eef.pvt(eef_cmd)
        if loop_was_running:
            self._restart_servo_loop()

    def reset(self):
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")

        loop_was_running = self._pause_servo_loop_if_running()
        left_joints = [-0.06,
        -1.12,
        0.92,
        1.36,
        -1.02,
        -1.34]
        right_joints = [0.06,
        -1.12,
        0.92,
        -1.36,
        1.02,
        1.34]
        velocities = [0.8] * self.config.arm_joints_num
        effort = [10.0] * self.config.arm_joints_num

        eef_cmd = ah.EEFCommand1()
        eef_cmd.pos = [0.0]
        eef_cmd.vel = [1.0]
        eef_cmd.current_threshold = [8.0]

        while True:
            left_arm_arrived = self.is_arm_arrive(left_joints, self.get_joint_pos()[0])
            left_eef_arrived = self.is_eef_arrive(eef_cmd.pos, self.get_eef_pos()[0])
            right_arm_arrived = self.is_arm_arrive(
                right_joints, self.get_joint_pos()[1]
            )
            right_eef_arrived = self.is_eef_arrive(eef_cmd.pos, self.get_eef_pos()[1])

            if (
                left_arm_arrived
                and left_eef_arrived
                and right_arm_arrived
                and right_eef_arrived
            ):
                break
            else:
                self.left_arm.pvt(left_joints, velocities, effort)
                self.right_arm.pvt(right_joints, velocities, effort)
                self.left_eef.pvt(eef_cmd)
                self.right_eef.pvt(eef_cmd)
                # print(self.get_joint_pos()[0], self.get_joint_pos()[1])
        if loop_was_running:
            self._restart_servo_loop()

    def stop_all(self):
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")

        # arm_joints = self.arm.state().pos

        # velocities = [0.0] * self.config.arm_joints_num
        # self.arm.pvt(arm_joints, velocities)

        # eef_state = self.eef.state()

        # eef_cmd = ah.EEFCommand1()
        # eef_cmd.pos = eef_state.pos
        # eef_cmd.vel = [0.0]
        # self.arm.pvt(eef_cmd)

        # logger.warning("airbot play arms and eefs stopped immediately")

    def _safe_shutdown(self, timeout: float = 10.0):
        logger.info("Starting safe shutdown procedure...")
        self._stop_servo_loop()
        self.disable_motors()
        self.left_arm.uninit()
        self.left_eef.uninit()
        self.right_arm.uninit()
        self.right_eef.uninit()
        logger.info("Motors disabled and uninitialized")

    def disconnect(self):
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")
        try:
            self._safe_shutdown()
        except Exception as e:
            logger.error(f"Safe shutdown failed: {e}")
            self.disable_motors()
            self.left_arm.uninit()
            self.left_eef.uninit()
            self.right_arm.uninit()
            self.right_eef.uninit()

        self._is_connected = False
        logger.info(f"{self} safely disconnected.")

    def plot_joint_comparison(self, save_path=None):
        """绘制关节数据对比图（时间对齐）"""
        aligned_model, aligned_filter = self.get_aligned_data()

  
        
        if not aligned_model or not aligned_filter:
            logger.warning("没有足够的数据进行对比")
            return
        
        # 创建图表
        fig, axes = plt.subplots(2, 6, figsize=(24, 8))
        fig.suptitle('joint comparison: model command vs filter command', fontsize=16)
        
        # 为每个关节创建子图
        for joint_idx in range(6):
   
            # 左臂
            ax_left = axes[0, joint_idx]    



            # 提取对齐后的数据
            model_times_left = [d['timestamp'] for d in aligned_model]
            model_joints_left = [d['left_joints'][joint_idx] for d in aligned_model]
            filter_joints_left = [d['left_joints'][joint_idx] for d in aligned_filter]
            
            ax_left.plot(model_times_left, model_joints_left, 'ro-', label='model command', 
                        alpha=0.7, linewidth=2, markersize=4)
            ax_left.plot(model_times_left, filter_joints_left, 'b^-', label='filter command', 
                        alpha=0.7, linewidth=1, markersize=3)
            ax_left.set_title(f'left joint {joint_idx+1}')
            ax_left.set_xlabel('time (s)')
            ax_left.set_ylabel('pos')
            ax_left.legend()
            ax_left.grid(True, alpha=0.3)

            # 右臂
            ax_right = axes[1, joint_idx]
            
            # 提取右臂数据
            model_joints_right = [d['right_joints'][joint_idx] for d in aligned_model]
            filter_joints_right = [d['right_joints'][joint_idx] for d in aligned_filter]
            
            ax_right.plot(model_times_left, model_joints_right, 'ro-', label='model command', 
                        alpha=0.7, linewidth=2, markersize=4)
            ax_right.plot(model_times_left, filter_joints_right, 'b^-', label='filter command', 
                        alpha=0.7, linewidth=1, markersize=3)
            ax_right.set_title(f'right joint {joint_idx+1}')
            ax_right.set_xlabel('time (s)')
            ax_right.set_ylabel('pos')
            ax_right.legend()
            ax_right.grid(True, alpha=0.3)
   
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"图表已保存到: {save_path}")
        
        plt.show()

    def plot_detailed_comparison(self, save_path=None):
        """绘制更详细的对比图，包括时间轴差异"""
        aligned_model, aligned_filter = self.get_aligned_data()
        
        if not aligned_model or not aligned_filter:
            logger.warning("没有足够的数据进行对比")
            return
        
        # 创建更详细的图表
        fig = plt.figure(figsize=(20, 12))
        
        # 选择第一个关节作为示例
        joint_idx = 0
        
        # 原始时间轴数据
        model_times_raw = [d['timestamp'] for d in self._model_commands]
        model_joints_raw = [d['left_joints'][joint_idx] for d in self._model_commands]
        
        filter_times_raw = [d['timestamp'] for d in self._filter_commands]
        filter_joints_raw = [d['left_joints'][joint_idx] for d in self._filter_commands]
        
        # 对齐后的数据
        aligned_times = [d['timestamp'] for d in aligned_model]
        aligned_model_joints = [d['left_joints'][joint_idx] for d in aligned_model]
        aligned_filter_joints = [d['left_joints'][joint_idx] for d in aligned_filter]
        
        # 子图1: 原始时间轴对比
        ax1 = plt.subplot(2, 2, 1)
        ax1.plot(model_times_raw, model_joints_raw, 'ro-', label='模型命令', alpha=0.7, markersize=3)
        ax1.plot(filter_times_raw, filter_joints_raw, 'b.-', label='滤波命令', alpha=0.7, markersize=1)
        ax1.set_title('原始时间轴对比 (左臂关节1)')
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('位置')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 子图2: 时间对齐后的对比
        ax2 = plt.subplot(2, 2, 2)
        ax2.plot(aligned_times, aligned_model_joints, 'ro-', label='模型命令', alpha=0.7, markersize=4)
        ax2.plot(aligned_times, aligned_filter_joints, 'b^-', label='滤波命令', alpha=0.7, markersize=3)
        ax2.set_title('时间对齐后对比 (左臂关节1)')
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('位置')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 子图3: 误差分析
        ax3 = plt.subplot(2, 2, 3)
        errors = [model - filt for model, filt in zip(aligned_model_joints, aligned_filter_joints)]
        ax3.plot(aligned_times, errors, 'g-', label='误差 (模型-滤波)', alpha=0.7)
        ax3.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        ax3.set_title('命令误差分析')
        ax3.set_xlabel('时间 (s)')
        ax3.set_ylabel('误差')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 子图4: 频率统计
        ax4 = plt.subplot(2, 2, 4)
        if len(model_times_raw) > 1:
            model_intervals = np.diff(model_times_raw)
            filter_intervals = np.diff(filter_times_raw)
            
            ax4.hist(model_intervals, bins=20, alpha=0.7, label=f'模型命令\n平均: {np.mean(model_intervals):.3f}s')
            ax4.hist(filter_intervals, bins=20, alpha=0.7, label=f'滤波命令\n平均: {np.mean(filter_intervals):.3f}s')
            ax4.set_title('命令间隔分布')
            ax4.set_xlabel('时间间隔 (s)')
            ax4.set_ylabel('频次')
            ax4.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"详细图表已保存到: {save_path}")
        
        plt.show()

    def save_aligned_data_to_csv(self, filepath):
        """保存对齐后的数据到CSV"""
        aligned_model, aligned_filter = self.get_aligned_data()
        
        if not aligned_model:
            logger.warning("没有对齐的数据可保存")
            return
        
        # 创建DataFrame
        df_data = []
        for i, (model_cmd, filter_cmd) in enumerate(zip(aligned_model, aligned_filter)):
            row = {
                'timestamp': model_cmd['timestamp'],
                'time_diff': abs(model_cmd['timestamp'] - filter_cmd['timestamp'])
            }
            
            for j in range(6):
                row[f'model_left_joint_{j+1}'] = model_cmd['left_joints'][j]
                row[f'model_right_joint_{j+1}'] = model_cmd['right_joints'][j]
                row[f'filter_left_joint_{j+1}'] = filter_cmd['left_joints'][j]
                row[f'filter_right_joint_{j+1}'] = filter_cmd['right_joints'][j]
                row[f'error_left_joint_{j+1}'] = model_cmd['left_joints'][j] - filter_cmd['left_joints'][j]
                row[f'error_right_joint_{j+1}'] = model_cmd['right_joints'][j] - filter_cmd['right_joints'][j]
            
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        df.to_csv(filepath, index=False)
        logger.info(f"对齐数据已保存到: {filepath}")

if __name__ == "__main__":
    follower = AirbotPTKFollower()
    follower.connect()

    now = time.time()
    action_cmd = {
        "left_joints": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "right_joints": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        # "eef": [0.0],
        "left_eef": [0.07],
        "right_eef": [0.07],
    }

    # diff = np.abs(np.subtract(follower.get_joint_pos(), action_cmd["joints"]))  # 新增误差计算
    # diff_eef = np.abs(np.subtract(follower.get_eef_pos(), action_cmd["eef"]))
    # while (
    #     not np.all(diff < 1e-3) and np.all(diff_eef < 1e-3) and time.time() - now <= 10
    # ):
    #     # while not np.all(diff < 1e-3) and time.time() - now <= 10:
    #     follower.send_action(action_cmd)
    #     diff = np.abs(np.subtract(follower.get_joint_pos(), action_cmd["joints"]))  # 新增误差计算
    #     diff_eef = np.abs(np.subtract(follower.get_eef_pos(), action_cmd["eef"]))
    #     time.sleep(0.001)

    follower.disconnect()
