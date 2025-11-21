#!/usr/bin/env python3
"""
AIRBOT Play 推理子系统

支持4种具身模型推理：ACT, DP, PI0, SmolVLA
支持同步和异步推理模式
"""

import argparse
import json
import os
import sys
import time
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

import yaml
import shutil
import pdb

from lerobot.cameras.configs import ColorMode, Cv2Rotation
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import hw_to_dataset_features
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.control_utils import init_keyboard_listener
from lerobot.utils.utils import log_say, init_logging
from lerobot.utils.visualization_utils import _init_rerun
from lerobot.record import record_loop

# 异步推理相关导入
#from lerobot.scripts.server.configs import RobotClientConfig
from lerobot_play.utils.robot_client import RobotClientConfig
from lerobot.scripts.server.helpers import visualize_action_queue_size

from .async_inference.robot_client import RobotClient
from .robots.airbot_play_follower.config_play_follower import AirbotPlayFollowerConfig
from .robots.airbot_ptk_follower.config_PTK_follower import AirbotPTKFollowerConfig
from .robots.airbot_ptk_follower.config_PTK_follower_LPS import AirbotPTKFollowerLPSConfig
from .robots.utils import make_robot_from_config


def _parse_cameras(cameras_obj: dict) -> dict:
    """解析相机配置，与 record.py 保持一致"""

    
    parsed: dict = {}
    for name, cfg in (cameras_obj or {}).items():
        cam_type = cfg.get("type")
        if cam_type == "opencv":
            parsed[name] = OpenCVCameraConfig(
                index_or_path=cfg.get("index_or_path", cfg.get("camera_index")),
                fps=int(cfg.get("fps", 30)),
                width=int(cfg.get("width", 640)),
                height=int(cfg.get("height", 480)),
                rotation=Cv2Rotation[cfg.get("rotation", "NO_ROTATION")],
            )
        elif cam_type == "realsense":
            parsed[name] = RealSenseCameraConfig(
                serial_number_or_name=str(cfg.get("serial_number_or_name", "")),
                fps=int(cfg.get("fps", 30)),
                width=int(cfg.get("width", 640)),
                height=int(cfg.get("height", 480)),
                color_mode=ColorMode[cfg.get("color_mode", "RGB")],
                use_depth=bool(cfg.get("use_depth", False)),
                rotation=Cv2Rotation[cfg.get("rotation", "NO_ROTATION")],
            )
        else:
            raise ValueError(f"Unsupported camera type: {cam_type}")
    return parsed


def _validate_model_path(model_path: str, policy:str) -> bool:
    """验证模型路径有效性"""
    if not os.path.exists(model_path):
        raise ValueError(f"Model path does not exist: {model_path}")

    # 检查是否为有效的模型目录
    if not os.path.isdir(model_path):
        raise ValueError(f"Model path is not a directory: {model_path}")

    # 检查是否包含必要的模型文件
    if "openpi"  not in policy:
        required_files = ["config.json", "pytorch_model.bin"]
        for file in required_files:
            if not os.path.exists(os.path.join(model_path, file)):
                print(f"Warning: {file} not found in model directory")

    return True


def _get_default_save_path(policy_type: str) -> str:
    """获取默认保存路径"""
    date_str = datetime.now().strftime("%Y-%m-%d")
    home_dir = os.path.expanduser("~")
    timestamp_ms = int(datetime.now().timestamp() * 1000)
    return os.path.join(
        home_dir,
        ".cache",
        "huggingface",
        "lerobot",
        f"{policy_type}_infer_{date_str}_{timestamp_ms}",
    )


def _create_save_directory(save_path: str) -> str:
    """创建保存目录"""
    os.makedirs(save_path, exist_ok=True)
    return save_path


def _parse_cli_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="AIRBOT Play/PTK inference entrypoint")

    # 必需参数
    parser.add_argument(
        "--policy",
        type=str,
        required=True,
        choices=["act", "dp", "pi0", "smolvla", "openpi_pi05"],
        help="Policy type: act, dp, pi0, smolvla",
    )
    parser.add_argument(
        "--task_description",
        type=str,
        required=True,
        help="Task description for inference",
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the model directory"
    )

    #openpi相关参数
    parser.add_argument(
        "--config_path", type=str, default="", help="Path to openpi config"
    )
    parser.add_argument(
        "--camera_names", type=List[str], default=["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"], help="camera names for openpi"
    )
    # 可选参数
    parser.add_argument(
        "--save_data", action="store_true", default=False, help="Save inference results"
    )
    parser.add_argument(
        "--async_infer",
        action="store_true",
        default=False,
        help="Use async inference (only for act and smolvla)",
    )
    parser.add_argument(
        "--num_episodes", type=int, default=1, help="Number of inference episodes"
    )
    parser.add_argument(
        "--chunk_size_threshold",
        type=float,
        default=0.5,
        help="Chunk size threshold for async inference",
    )
    parser.add_argument(
        "--episode_time_sec",
        type=int,
        default=100,
        help="Duration of each episode in seconds",
    )
    parser.add_argument("--fps", type=int, default=30, help="Inference FPS")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device")
    parser.add_argument(
        "--server_address",
        type=str,
        default="localhost:8080",
        help="Server address for async inference",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="Custom save path for inference results",
    )

    # 机器人配置参数（与 record.py 保持一致）
    parser.add_argument(
        "--robot.type",
        dest="robot_type",
        type=str,
        default="airbot_PTK_follower",
        choices=["airbot_play_follower", "airbot_PTK_follower","airbot_PTK_follower_LPS"],
        help="Robot type: airbot_play_follower (single arm) or airbot_PTK_follower (dual arm)",
    )
    parser.add_argument(
        "--robot.port",
        dest="robot_port",
        type=str,
        default="can0",
        help="Robot port (for airbot_play_follower)",
    )
    parser.add_argument(
        "--robot.left_arm_port",
        dest="robot_left_arm_port",
        type=str,
        default="can0",
        help="Left arm port (for airbot_PTK_follower)",
    )
    parser.add_argument(
        "--robot.right_arm_port",
        dest="robot_right_arm_port",
        type=str,
        default="can1",
        help="Right arm port (for airbot_PTK_follower)",
    )
    parser.add_argument(
        "--robot.id", dest="robot_id", type=str, default="PTK_follower", help="Robot ID"
    )
    parser.add_argument(
        "--robot.cameras",
        dest="robot_cameras",
        type=str,
        default=None,
        help="Camera configuration as JSON string",
    )


    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    """验证命令行参数"""
    # 验证异步推理支持
    if args.async_infer and args.policy not in ["act", "smolvla", "openpi_pi05"]:
        raise ValueError(f"Async inference not supported for policy: {args.policy}")

    # 验证模型路径
    _validate_model_path(args.model_path, args.policy)

    # 验证相机配置
    if args.robot_cameras:
        try:
            cameras_config = json.loads(args.robot_cameras)
            _parse_cameras(cameras_config)
        except (json.JSONDecodeError, ValueError) as e:
            raise ValueError(f"Invalid camera configuration: {e}")


def _load_policy(policy_type: str, model_path: str, device: str):
    """加载策略模型"""
    log_say(f"Loading {policy_type} policy from {model_path}")
    start_time = time.time()

    try:
        if policy_type == "act":
            policy = ACTPolicy.from_pretrained(model_path)
        elif policy_type == "dp":
            policy = DiffusionPolicy.from_pretrained(model_path)
        elif policy_type == "pi0":
            policy = PI0Policy.from_pretrained(model_path, local_files_only=True)
        elif policy_type == "smolvla":
            policy = SmolVLAPolicy.from_pretrained(model_path)
        else:
            raise ValueError(f"Unsupported policy type: {policy_type}")

        load_time = time.time() - start_time
        log_say(f"Policy loaded successfully in {load_time:.2f} seconds")
        return policy

    except Exception as e:
        raise RuntimeError(f"Failed to load policy: {e}")


def _create_robot_config(args: argparse.Namespace):
    """创建机器人配置"""
    camera_config = {}
    if args.robot_cameras:
        camera_config = _parse_cameras(json.loads(args.robot_cameras))

    if args.robot_type == "airbot_play_follower":
        return AirbotPlayFollowerConfig(
            can_port=args.robot_port,
            id=args.robot_id,
            cameras=camera_config,
        )
    elif args.robot_type == "airbot_PTK_follower":
        return AirbotPTKFollowerConfig(
            left_arm_port=args.robot_left_arm_port,
            right_arm_port=args.robot_right_arm_port,
            id=args.robot_id,
            cameras=camera_config,
        )
    elif args.robot_type == "airbot_PTK_follower_LPS":
        return AirbotPTKFollowerLPSConfig(
            left_arm_port=args.robot_left_arm_port,
            right_arm_port=args.robot_right_arm_port,
            id=args.robot_id,
            cameras=camera_config,
        )
    else:
        raise ValueError(f"Unsupported robot type: {args.robot_type}")


def _create_dataset(robot, fps: int, save_path: str) -> LeRobotDataset:
    """创建数据集"""
    action_features = hw_to_dataset_features(robot.action_features, "action")
    obs_features = hw_to_dataset_features(robot.observation_features, "observation")
    dataset_features = {**action_features, **obs_features}

    return LeRobotDataset.create(
        repo_id=save_path,
        fps=fps,
        features=dataset_features,
        robot_type=robot.name,
        use_videos=True,
        image_writer_threads=4,
    )


def _run_sync_inference(args: argparse.Namespace) -> Dict[str, Any]:
    """运行同步推理"""
    log_say("Starting synchronous inference")
    start_time = time.time()

    # 创建机器人配置

    robot_config = _create_robot_config(args)
    robot = make_robot_from_config(robot_config)

    # 加载策略
    policy = _load_policy(args.policy, args.model_path, args.device)

    # 创建保存路径
    if args.save_path:
        save_path = args.save_path
    else:
        save_path = _get_default_save_path(args.policy)

    # if args.save_data:
    #     save_path = _create_save_directory(save_path)
    #     log_say(f"Data will be saved to: {save_path}")

    # 创建数据集
    dataset = _create_dataset(robot, args.fps, save_path)

    # 初始化键盘监听和可视化
    _, events = init_keyboard_listener()
    if args.save_data:
        _init_rerun(session_name="inference")

    # 连接机器人
    robot.connect()

    try:
        for episode_idx in range(args.num_episodes):
            log_say(
                f"Running inference episode {episode_idx + 1} of {args.num_episodes}"
            )

            # 运行推理
            record_loop(
                robot=robot,
                events=events,
                fps=args.fps,
                policy=policy,
                dataset=dataset,
                control_time_s=args.episode_time_sec,
                single_task=args.task_description,
                display_data=False,
            )

            # 保存数据
            dataset.save_episode()

            # 机器人归零
            if episode_idx < args.num_episodes - 1:  # 不是最后一轮
                log_say("Resetting robot to zero position")
                robot.return_zero()

        execution_time = time.time() - start_time
        log_say(f"Synchronous inference completed in {execution_time:.2f} seconds")

        return {
            "status": "success",
            "policy": args.policy,
            "task": args.task_description,
            "episodes_completed": args.num_episodes,
            "data_saved": args.save_data,
            "execution_time": execution_time,
            "save_path": save_path if args.save_data else None,
            "performance_stats": {
                "total_time": execution_time,
                "avg_episode_time": execution_time / args.num_episodes,
            },
        }

    finally:
        # 清理资源
        if not args.save_data:
            shutil.rmtree(save_path)
        robot.disconnect()
        for cam in robot.cameras.values():
            cam.disconnect()


def _run_async_inference(args: argparse.Namespace) -> Dict[str, Any]:
    """运行异步推理"""
    log_say("Starting asynchronous inference")
    start_time = time.time()

    # 创建机器人配置
    robot_config = _create_robot_config(args)

   

    # 创建客户端配置
    client_cfg = RobotClientConfig(
        robot=robot_config,
        server_address=args.server_address,
        policy_device=args.device,
        policy_type=args.policy,
        pretrained_name_or_path=args.model_path,
        chunk_size_threshold=args.chunk_size_threshold,
        actions_per_chunk=100 if args.policy == "act" else 50,
        debug_visualize_queue_size=True,
        #openpi
        config_path=args.config_path,
        task=args.task_description,
        camera_names=args.camera_names,
        #Adjust the fps based on inference latency
        fps=args.fps,
    )



    # 创建并启动客户端
   
    client = RobotClient(client_cfg)

    if not client.start():
        raise RuntimeError("Failed to start RobotClient")


    try:
        # 启动动作接收线程
        action_receiver_thread = threading.Thread(
            target=client.receive_actions, daemon=True
        )
        action_receiver_thread.start()

        # 运行控制循环
        for episode_idx in range(args.num_episodes):
            log_say(
                f"Running async inference episode {episode_idx + 1} of {args.num_episodes}"
            )
      
            try:
                client.control_loop(args.task_description)
            except KeyboardInterrupt:
                log_say("Inference interrupted by user")
                break

            # 机器人归零
            if episode_idx < args.num_episodes - 1:  # 不是最后一轮
                log_say("Resetting robot to zero position")
                # 异步推理的归零需要特殊处理
                time.sleep(2)  # 等待动作完成

        execution_time = time.time() - start_time
        log_say(f"Asynchronous inference completed in {execution_time:.2f} seconds")

        return {
            "status": "success",
            "policy": args.policy,
            "task": args.task_description,
            "episodes_completed": args.num_episodes,
            "data_saved": False,  # 异步推理暂不支持数据保存
            "execution_time": execution_time,
            "save_path": None,
            "performance_stats": {
                "total_time": execution_time,
                "avg_episode_time": execution_time / args.num_episodes,
            },
        }

    except KeyboardInterrupt:
        client.stop()
        # action_receiver_thread.join()
        # (Optionally) plot the action queue size
        visualize_action_queue_size(client.action_queue_size)

    finally:
        # 清理资源
        client.stop()
        # action_receiver_thread.join(timeout=5.0)
        visualize_action_queue_size(client.action_queue_size)


def main():
    """主函数"""
    init_logging()

    try:
        # 解析命令行参数
        args = _parse_cli_args()

        # 验证参数
        _validate_args(args)

        log_say(f"Starting inference with policy: {args.policy}")
        log_say(f"Task description: {args.task_description}")
        log_say(f"Model path: {args.model_path}")
        log_say(f"Async inference: {args.async_infer}")
        log_say(f"Number of episodes: {args.num_episodes}")

        # 运行推理
        if args.async_infer:
            result = _run_async_inference(args)
        else:
            result = _run_sync_inference(args)

        # 输出结果
        print(json.dumps(result, indent=2))

    except Exception as e:
        error_result = {
            "status": "error",
            "error_type": type(e).__name__,
            "error_message": str(e),
            "suggestion": "Please check your configuration and try again",
        }
        print(json.dumps(error_result, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
