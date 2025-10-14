# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Example command:
```shell
python src/lerobot/scripts/server/robot_client.py \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1920, height: 1080, fps: 30}}" \
    --robot.id=black \
    --task="dummy" \
    --server_address=127.0.0.1:8080 \
    --policy_type=act \
    --pretrained_name_or_path=user/model \
    --policy_device=mps \
    --actions_per_chunk=50 \
    --chunk_size_threshold=0.5 \
    --aggregate_fn_name=weighted_average \
    --debug_visualize_queue_size=True
```
uv run examples/airbot/airbot_client.py \
    --policy_config.config_path data/ptk_place_blocks_pi0/ \
    --policy_config.checkpoint_dir checkpoints/ptk_place_blocks/pi0/49999/ \
    --robot_config.camera_index "[usb-0000:00:14.0-13, usb-0000:00:14.0-3.1, usb-0000:00:14.0-4.2]"
"""
import logging
import pickle  # nosec
import threading
import time
from collections.abc import Callable
from pprint import pformat
from queue import Queue
from typing import List, Union, Any
import tyro
import draccus
import grpc
import torch
from dataclasses import asdict,dataclass, field
import os

from transport.helpers import (
    FPSTracker,
    get_logger,
    visualize_action_queue_size,
)
from transport import (
    services_pb2,  # type: ignore
    services_pb2_grpc,  # type: ignore
)
from transport.utils import grpc_channel_options, send_bytes_in_chunks

from airbot_data_collection.basis import SystemMode
from airbot_py.arm import SpeedProfile
from airbot_data_collection.basis import System
from pydantic import BaseModel

import numpy as np
from policy_server import(
    Action,
    Observation,
    RawObservation,
    TimedAction,
    TimedObservation,
)
import pdb

from play_operator_ah import RobotAH as Robot



AGGREGATE_FUNCTIONS = {
    "weighted_average": lambda old, new: 0.3 * old + 0.7 * new,
    "latest_only": lambda old, new: new,
    "average": lambda old, new: 0.5 * old + 0.5 * new,
    "conservative": lambda old, new: 0.7 * old + 0.3 * new,
}

def get_aggregate_function(name: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Get aggregate function by name from registry."""
    if name not in AGGREGATE_FUNCTIONS:
        available = list(AGGREGATE_FUNCTIONS.keys())
        raise ValueError(f"Unknown aggregate function '{name}'. Available: {available}")
    return AGGREGATE_FUNCTIONS[name]

def interpolate_action(step_length, prev_action, cur_action):
    steps = np.array(step_length)
    diff = np.abs(cur_action[:14] - prev_action[:14])
    step = np.ceil(diff / steps).astype(int)
    step = np.max(step)
    if step <= 1:
        return cur_action[np.newaxis, :]
    #new_actions = np.linspace(prev_action[:14], cur_action[:14], step + 1)
    new_actions = np.linspace(prev_action[:14], cur_action[:14], 10)
    return new_actions[1:]

@dataclass
class RobotAHConfig:
    """Configuration for the AIRBOT robot."""

    robot_type: str = field(default="play") 
    robot_groups: List[str] = field(default_factory=lambda: ["left", "right"])
    robot_interface: List[str] = field(default_factory=lambda: ["can_left", "can_right"])
    camera_names: List[str] = field(default_factory=lambda: ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"])
    camera_index: List[Union[int, str]] = field(default_factory=lambda: [2, 4, 6])
    init_pos: List[List[float]] = field(default_factory=lambda: [
        [-0.06, -1.12, 0.92, 1.36, -1.02, -1.34, 0.0],
        [0.06, -1.12, 0.92, -1.36, 1.02, 1.34, 0.0]
    ])

    def __post_init__(self):
        # 确保 camera_names 和 camera_index 长度一致
        while len(self.camera_names) > len(self.camera_index):
            self.camera_names.pop()
        while len(self.camera_index) > len(self.camera_names):
            self.camera_index.pop()

    @classmethod
    def from_dict(cls, config_dict: dict) -> "RobotAHConfig":
        """Create a LocalPolicyConfig from a dictionary."""
        return cls(**config_dict)
    
    def to_dict(self) -> dict:
        """Convert the configuration to a dictionary."""
        return {
            "robot_type": self.robot_type,
            "robot_groups": self.robot_groups,
            "robot_interface": self.robot_interface,
            "camera_names":self.camera_names,
            "camera_index": self.camera_index,
            "init_pos": self.init_pos,
        }

@dataclass
class LocalPolicyConfig:
    """Configuration for the local policy client."""
    
    config_path: str = field(default="")  # 添加默认值
    checkpoint_dir: str = field(default="")  # 添加默认值
    seed: int = field(default=-1)
    policy_type: str = field(default="pi0")
    prompt: str = field(default="place all the blocks into the plate")
    actions_per_chunk: int = field(default=50)
    camera_names:List[str]=field(default_factory=lambda: ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"])
    num_steps: int = field(default=5)

    def __post_init__(self):
        # 只在提供了非空值时进行检查
        if self.config_path and not os.path.exists(os.path.join(self.config_path, "config.py")):
            raise ValueError(f"config.py in {self.config_path} must exist, please check.")
        
        if self.checkpoint_dir and not os.path.exists(self.checkpoint_dir):
            raise ValueError(f"can't find path:{self.checkpoint_dir}, please check.") 
        
        print("LocalPolicyConfig 初始化完成")
        print(f"seed: {self.seed}, policy_type: {self.policy_type}")

    @classmethod
    def from_dict(cls, config_dict: dict) -> "LocalPolicyConfig":
        """Create a LocalPolicyConfig from a dictionary."""
        return cls(**config_dict)
    
    def to_dict(self) -> dict:
        """Convert the configuration to a dictionary."""
        return {
            "config_path": self.config_path,
            "checkpoint_dir": self.checkpoint_dir,
            "seed": self.seed,
            "policy_type":self.policy_type,
            "prompt": self.prompt,
            "actions_per_chunk": self.actions_per_chunk,
            "num_steps": self.num_steps,
        }

@dataclass
class RobotClientConfig:
    """Configuration for the inference script."""
    
    policy_config: LocalPolicyConfig = field(default_factory=LocalPolicyConfig)
    robot_config: RobotAHConfig = field(default_factory=RobotAHConfig)
    server_address: str = field(default="127.0.0.1:8080")
    fps: int = field(default=30)
    step_length: List[float] = field(default_factory=lambda: [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.05,\
                                                              0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.05,])
    reset_action: List[float] = field(default_factory=lambda: [-0.06, -1.12, 0.92, 1.36, -1.02, -1.34, 0.0,\
                                                               0.06, -1.12, 0.92, -1.36, 1.02, 1.34, 0.0])
    interpolate: bool = field(default=True)
    min_chunk_size_execute: int = field(default=10)
    chunk_size_threshold: float = field(default=0.5)
    debug: bool = field(default=False)
    task: str = field(default="dummy") 
    aggregate_fn_name: str = field(
        default="latest_only",
        metadata={"help": f"Name of aggregate function to use. Options: {list(AGGREGATE_FUNCTIONS.keys())}"},
    )
    debug_visualize_queue_size: bool = field(default=True)

    def __post_init__(self):
        """Validate configuration after initialization."""
        if not self.server_address:
            raise ValueError("server_address cannot be empty")

        if self.chunk_size_threshold < 0 or self.chunk_size_threshold > 1:
            raise ValueError(f"chunk_size_threshold must be between 0 and 1, got {self.chunk_size_threshold}")

        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")


        self.aggregate_fn = get_aggregate_function(self.aggregate_fn_name)
    
    @property
    def environment_dt(self) -> float:
        """Environment time step, in seconds"""
        return 1 / self.fps


    @classmethod
    def from_dict(cls, config_dict: dict) -> "RobotClientConfig":
        """Create a LocalPolicyConfig from a dictionary."""
        return cls(**config_dict)
    
    def to_dict(self) -> dict:
        """Convert the configuration to a dictionary."""
        return {
            "policy_config": self.policy_config,
            "robot_config": self.robot_config,
            "server_address": self.server_address,
            "fps":self.fps,
            "step_length": self.step_length,
            "reset_action": self.reset_action,
            "interpolate": self.interpolate,
            "min_chunk_size_execute": self.min_chunk_size_execute,
            "chunk_size_threshold": self.chunk_size_threshold,
            "debug":self.debug,
            "step_length": self.step_length,
            "task": self.task,
        }
    

class AutoConfig(BaseModel):
    chunk_size_predict: int = 0
    state_dim: int = -1
    camera_names: list[str] = []
    observation: dict = {"qpos": None, "images": {}}


"""

Configuration completed.

"""




class RobotClient:
    prefix = "airbot_client"
    logger = get_logger(prefix)

    def __init__(self, config: RobotClientConfig):
        """Initialize RobotClient with unified configuration.

        Args:
            config: RobotClientConfig containing all configuration parameters
        """
        # Store configuration
        self.config = config
        self.policy_config = config.policy_config
        self.robot = Robot(config.robot_config)
        # Cytham：添加robot的初始设置
        self.robot.switch_mode(SystemMode.RESETTING)#currently no use
        self.robot.set_speed_profile("slow")
        self.robot.send_action(config.reset_action)
        self.camera_names = config.robot_config.camera_names
        self.step_length = config.step_length
        self.interpolate = config.interpolate

        # Use environment variable if server_address is not provided in config
        self.server_address = config.server_address

        self.channel = grpc.insecure_channel(
            self.server_address, grpc_channel_options(initial_backoff=f"{config.environment_dt:.4f}s")
        )
        self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)
        self.logger.info(f"Initializing client to connect to server at {self.server_address}")

        self.shutdown_event = threading.Event()

        # Initialize client side variables
        self.latest_action_lock = threading.Lock()
        self.latest_action = -1
        self.action_chunk_size = -1
        self.pre_action = config.reset_action

        self._chunk_size_threshold = config.chunk_size_threshold

        self.action_queue = Queue()
        self.action_queue_lock = threading.Lock()  # Protect queue operations
        self.action_queue_size = []
        self.start_barrier = threading.Barrier(2)  # 2 threads: action receiver, control loop


    

        # FPS measurement
        # default fps=30
        self.fps_tracker = FPSTracker(target_fps=self.config.fps)

        self.logger.info("Robot connected and ready")

        # Use an event for thread-safe coordination
        # must_go决定是否应该开始处理当前observation
        self.must_go = threading.Event()
        self.must_go.set()  # Initially set - observations qualify for direct processing

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    def start(self):
        """Start the robot client and connect to the policy server"""
        try:
            # client-server handshake
            start_time = time.perf_counter()
            self.stub.Ready(services_pb2.Empty())
            end_time = time.perf_counter()
            self.logger.debug(f"Connected to policy server in {end_time - start_time:.4f}s")

            # send policy instructions
            policy_config_bytes = pickle.dumps(self.policy_config)
            policy_setup = services_pb2.PolicySetup(data=policy_config_bytes)

            self.logger.info("Sending policy instructions to policy server")
            self.logger.debug(
                f"Policy type: {self.policy_config.policy_type} | "
                f"Prompt: {self.policy_config.prompt}"
            )
            
            self.stub.SendPolicyInstructions(policy_setup)

            self.shutdown_event.clear()

            return True

        except grpc.RpcError as e:
            self.logger.error(f"Failed to connect to policy server: {e}")
            return False

    def stop(self):
        """Stop the robot client"""
        self.shutdown_event.set()

        self.robot.shutdown()
        self.logger.debug("Robot disconnected")

        self.channel.close()
        self.logger.debug("Client stopped, channel closed")

    def send_observation(
        self,
        obs: TimedObservation,
    ) -> bool:
        """Send observation to the policy server.
        Returns True if the observation was sent successfully, False otherwise."""
        if not self.running:
            raise RuntimeError("Client not running. Run RobotClient.start() before sending observations.")

        if not isinstance(obs, TimedObservation):
            raise ValueError("Input observation needs to be a TimedObservation!")

        start_time = time.perf_counter()
        observation_bytes = pickle.dumps(obs)
        serialize_time = time.perf_counter() - start_time
        self.logger.debug(f"Observation serialization time: {serialize_time:.6f}s")

      
        try:
            observation_iterator = send_bytes_in_chunks(
                observation_bytes,
                services_pb2.Observation,
                log_prefix="[CLIENT] Observation",
                silent=True,
            )
            _ = self.stub.SendObservations(observation_iterator)
            obs_timestep = obs.get_timestep()
            self.logger.info(f"Sent observation #{obs_timestep} | ")

            return True

        except grpc.RpcError as e:
            self.logger.error(f"Error sending observation #{obs.get_timestep()}: {e}")
            return False

    def _inspect_action_queue(self):
        with self.action_queue_lock:
            queue_size = self.action_queue.qsize()
            timestamps = sorted([action.get_timestep() for action in self.action_queue.queue])
        self.logger.debug(f"Queue size: {queue_size}, Queue contents: {timestamps}")
        return queue_size, timestamps

    def _aggregate_action_queues(
        self,
        incoming_actions: list[TimedAction],
        aggregate_fn: Callable[[np.ndarray,np.ndarray],np.ndarray] | None = None,
    ):
        """Finds the same timestep actions in the queue and aggregates them using the aggregate_fn"""
        if aggregate_fn is None:
            # default aggregate function: take the latest action
            def aggregate_fn(x1, x2):
                return x2

        future_action_queue = Queue()
        with self.action_queue_lock:
            internal_queue = self.action_queue.queue

        current_action_queue = {action.get_timestep(): action.get_action() for action in internal_queue}

        for new_action in incoming_actions:
            with self.latest_action_lock:
                latest_action = self.latest_action

            # New action is older than the latest action in the queue, skip it
            if new_action.get_timestep() <= latest_action:
                continue

            # If the new action's timestep is not in the current action queue, add it directly
            elif new_action.get_timestep() not in current_action_queue:
                future_action_queue.put(new_action)
                continue

            # If the new action's timestep is in the current action queue, aggregate it
            # TODO: There is probably a way to do this with broadcasting of the two action tensors
            future_action_queue.put(
                TimedAction(
                    timestamp=new_action.get_timestamp(),
                    timestep=new_action.get_timestep(),
                    action=aggregate_fn(
                        current_action_queue[new_action.get_timestep()], new_action.get_action()
                    ),
                )
            )

        with self.action_queue_lock:
            self.action_queue = future_action_queue

    def receive_actions(self, verbose: bool = False):
        """Receive actions from the policy server"""
        # Wait at barrier for synchronized start
        # 使用屏障（Barrier） 进行线程同步。
        # 这确保了所有线程（如环境执行线程、动作接收线程等）都准备就绪后，再同时开始工作，避免数据不同步
        self.logger.info("🎯 Action receiver thread ENTERED method")
        self.start_barrier.wait()
        self.logger.info("Barrier passed, thread starting main loop")
        
        while self.running:
            try:
                # Use StreamActions to get a stream of actions from the server
                # #向策略服务器请求数据）（action chunk）
                print("Trying to get Actions!")
                actions_chunk = self.stub.GetActions(services_pb2.Empty())
            
                if len(actions_chunk.data) == 0:
                    continue  # received `Empty` from server, wait for next call

                #接收到服务器发送的所有action chunk的时间
                receive_time = time.time()

                # Deserialize bytes back into list[TimedAction]
                #将收到的字节流反序列化
                deserialize_start = time.perf_counter()
                timed_actions = pickle.loads(actions_chunk.data)  # nosec
                deserialize_time = time.perf_counter() - deserialize_start

                self.action_chunk_size = max(self.action_chunk_size, len(timed_actions))

                print(f"🎯 Get Actions, Actions_chunk_size:{self.action_chunk_size}!")

                # Calculate network latency if we have matching observations
                # 计算网络通信延迟
                if len(timed_actions) > 0 and verbose:
                    with self.latest_action_lock:
                        latest_action = self.latest_action

                    self.logger.debug(f"Current latest action: {latest_action}")

                    # Get queue state before changes
                    old_size, old_timesteps = self._inspect_action_queue()
                    if not old_timesteps:
                        old_timesteps = [latest_action]  # queue was empty

                    # Get queue state before changes???为什么重复了两遍？
                    old_size, old_timesteps = self._inspect_action_queue()
                    if not old_timesteps:
                        old_timesteps = [latest_action]  # queue was empty

                    # Log incoming actions
                    #  记录到来的动作的时间步
                    incoming_timesteps = [a.get_timestep() for a in timed_actions]
                    #将接收数据的时间减去action chunk中第一个动作发送的时间，得到服务器到客户端的延迟
                    first_action_timestep = timed_actions[0].get_timestep()
                    server_to_client_latency = (receive_time - timed_actions[0].get_timestamp()) * 1000

                    self.logger.info(
                        f"Received action chunk for step #{first_action_timestep} | "
                        f"Latest action: #{latest_action} | "
                        f"Incoming actions: {incoming_timesteps[0]}:{incoming_timesteps[-1]} | "
                        f"Network latency (server->client): {server_to_client_latency:.2f}ms | "
                        f"Deserialization time: {deserialize_time * 1000:.2f}ms"
                    )

                # Update action queue
                #将接收到的新动作列表 (timed_actions) 与客户端已有的动作队列进行合并或排序
                start_time = time.perf_counter()
                self._aggregate_action_queues(timed_actions, self.config.aggregate_fn)
                queue_update_time = time.perf_counter() - start_time

                #通知其他等待线程队列里有新数据可用
                self.must_go.set()  # after receiving actions, next empty queue triggers must-go processing!

                if verbose:
                    # Get queue state after changes
                    new_size, new_timesteps = self._inspect_action_queue()

                    with self.latest_action_lock:
                        latest_action = self.latest_action

                    self.logger.info(
                        f"Latest action: {latest_action} | "
                        f"Old action steps: {old_timesteps[0]}:{old_timesteps[-1]} | "
                        f"Incoming action steps: {incoming_timesteps[0]}:{incoming_timesteps[-1]} | "
                        f"Updated action steps: {new_timesteps[0]}:{new_timesteps[-1]}"
                    )
                    self.logger.debug(
                        f"Queue update complete ({queue_update_time:.6f}s) | "
                        f"Before: {old_size} items | "
                        f"After: {new_size} items | "
                    )

            except grpc.RpcError as e:
                self.logger.error(f"Error receiving actions: {e}")

    def actions_available(self):
        """Check if there are actions available in the queue"""
        with self.action_queue_lock:
            return not self.action_queue.empty()

    def _action_tensor_to_action_dict(self, action_tensor: torch.Tensor) -> dict[str, float]:
        action = {key: action_tensor[i].item() for i, key in enumerate(self.robot.action_features)}
        return action

    def control_loop_action(self, verbose: bool = False) -> dict[str, Any]:
        """Reading and performing actions in local queue"""
        # Lock only for queue operations
        get_start = time.perf_counter()
        with self.action_queue_lock:
            self.action_queue_size.append(self.action_queue.qsize())
            # Get action from queue
            timed_action = self.action_queue.get_nowait()
        get_end = time.perf_counter() - get_start
        #busy_wait(1 / 25 - get_end)

        #cytham: move to up
        if self.interpolate:
            interp_actions = interpolate_action(self.step_length, self.pre_action, timed_action.get_action())
            for act in interp_actions:
                _performed_action = act
                self.robot.send_action(act)
                time.sleep(1.0 / 250) 
        else:
            _performed_action = self.robot.send_action(
                timed_action.get_action()
            )


        with self.latest_action_lock:
            self.latest_action = timed_action.get_timestep()
            self.pre_action = timed_action.get_action()

        if verbose:
            with self.action_queue_lock:
                current_queue_size = self.action_queue.qsize()

            self.logger.debug(
                f"Ts={timed_action.get_timestamp()} | "
                f"Action #{timed_action.get_timestep()} performed | "
                f"Queue size: {current_queue_size}"
            )

            self.logger.debug(
                f"Popping action from queue to perform took {get_end:.6f}s | Queue size: {current_queue_size}"
            )

        return _performed_action

    def _ready_to_send_observation(self):
        """Flags when the client is ready to send an observation"""
        """
        如果当前队列里存在的action数量低于一定的比例，返回True，立刻发送观测
        """
        with self.action_queue_lock:
            return self.action_queue.qsize() / self.action_chunk_size <= self._chunk_size_threshold

    def control_loop_observation(self, task: str, verbose: bool = False) -> RawObservation:
        try:
            # Get serialized observation bytes from the function
            start_time = time.perf_counter()

            obs = self.robot.capture_observation()
            qpos = self.robot.get_qpos(obs)
            image_dict = {}
            for camera_name in self.camera_names:
                image_dict[f"observation/{camera_name}"] = obs[f"{camera_name}/color/image_raw"]["data"]
            raw_observation: RawObservation = {"qpos": np.array(qpos), "images": image_dict}
          


            raw_observation["task"] = task

            with self.latest_action_lock:
                latest_action = self.latest_action

            #给当前观测加上时间戳，并记录当前行动步
            observation = TimedObservation(
                timestamp=time.time(),  # need time.time() to compare timestamps across client and server
                observation=raw_observation,
                timestep=max(latest_action, 0),
            )

            obs_capture_time = time.perf_counter() - start_time

            # If there are no actions left in the queue, the observation must go through processing!
            with self.action_queue_lock:
                observation.must_go = self.must_go.is_set() and self.action_queue.empty()
                current_queue_size = self.action_queue.qsize()

            _ = self.send_observation(observation)

            self.logger.debug(f"QUEUE SIZE: {current_queue_size} (Must go: {observation.must_go})")

            if observation.must_go:
                # must-go event will be set again after receiving actions
                self.must_go.clear()

            if verbose:
                # Calculate comprehensive FPS metrics
                # 全程跟踪真实的平均fps
                fps_metrics = self.fps_tracker.calculate_fps_metrics(observation.get_timestamp())

                self.logger.info(
                    f"Obs #{observation.get_timestep()} | "
                    f"Avg FPS: {fps_metrics['avg_fps']:.2f} | "
                    f"Target: {fps_metrics['target_fps']:.2f}"
                )

                self.logger.debug(
                    f"Ts={observation.get_timestamp():.6f} | Capturing observation took {obs_capture_time:.6f}s"
                )

            return raw_observation

        except Exception as e:
            self.logger.error(f"Error in observation sender: {e}")

    def control_loop(self, task: str, verbose: bool = False) -> tuple[Observation, Action]:
        """Combined function for executing actions and streaming observations"""
        # Wait at barrier for synchronized start
       
        self.start_barrier.wait()
        self.logger.info("Control loop thread starting")

        _performed_action = None
        _captured_observation = None

        while self.running:
            control_loop_start = time.perf_counter()
            """Control loop: (1) Performing actions, when available
                行动队列非空，机器人执行行动
            """
            
            if self.actions_available():
                _performed_action = self.control_loop_action(verbose)

            """Control loop: (2) Streaming observations to the remote policy server"""
            if self._ready_to_send_observation():
                _captured_observation = self.control_loop_observation(task, verbose)

            self.logger.info(f"Control loop (ms): {(time.perf_counter() - control_loop_start) * 1000:.2f}")
            # Dynamically adjust sleep time to maintain the desired control frequency
            time.sleep(max(0, self.config.environment_dt - (time.perf_counter() - control_loop_start)))

        return _captured_observation, _performed_action


@draccus.wrap()
def async_client(cfg: RobotClientConfig):
    logging.info(pformat(asdict(cfg)))

    #1.create the robot client
    client = RobotClient(cfg)

    if client.start():
        client.logger.info("Starting action receiver thread...")

        # 2.Create and start action receiver thread
        action_receiver_thread = threading.Thread(target=client.receive_actions, daemon=True)

        # 3.Start action receiver thread
        action_receiver_thread.start()

        try:
            # 4.The main thread runs the control loop
            client.control_loop(task=cfg.task)

        except KeyboardInterrupt:
            client.logger.info("🛑 Received KeyboardInterrupt (Ctrl+C)")
        except Exception as e:
            client.logger.error(f"💥 Unexpected error in main thread: {e}")
            import traceback
            client.logger.error(f"Stack trace: {traceback.format_exc()}")
        finally:
            client.logger.info("🧹 Starting cleanup process...")
            

            if cfg.debug_visualize_queue_size:
               visualize_action_queue_size(client.action_queue_size)

            client.stop()
            
            if action_receiver_thread and action_receiver_thread.is_alive():
                client.logger.info("⏳ Waiting for action receiver thread to finish...")
                action_receiver_thread.join(timeout=5.0) 
                
                if action_receiver_thread.is_alive():
                    client.logger.warning("⚠️ Action receiver thread did not finish in time")
                else:
                    client.logger.info("✅ Action receiver thread finished")
            

            
            client.logger.info("👋 Client stopped completely")


if __name__ == "__main__":
    async_client()  # run the client
