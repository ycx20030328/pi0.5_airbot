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
Example:
```shell
python src/lerobot/scripts/server/policy_server.py \
     --host=127.0.0.1 \
     --port=8080 \
     --fps=30 \
     --inference_latency=0.033 \
     --obs_queue_timeout=1
```
"""

import logging
import pickle  # nosec
import threading
import time
from concurrent import futures
from dataclasses import asdict,dataclass, field
from pprint import pformat
from queue import Empty, Queue
import os
import draccus
import grpc
import torch
from typing import Any, List
from transport.helpers import (
    FPSTracker,
    TimedData,
    get_logger,
    observations_similar,
)
from transport import (
    services_pb2,  # type: ignore
    services_pb2_grpc,  # type: ignore
)
from transport.utils import receive_bytes_in_chunks

from openpi.policies.policy import Policy
from openpi.policies.policy_config import create_trained_policy
from airbot_data_config import get_config
from airbot_data_config import get_task_config
import numpy as np

import pdb

DEFAULT_FPS=20
"""Server side: Running inference on (at most) 1/fps"""
DEFAULT_INFERENCE_LATENCY = 1 / DEFAULT_FPS
"""Server side: Timeout for observation queue in seconds"""
DEFAULT_OBS_QUEUE_TIMEOUT = 2


os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="true"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]="0.9"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"]="platform"
os.environ["JAX_TRACEBACK_FILTERING"] = "off"

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

Action = np.ndarray

@dataclass
class TimedAction(TimedData):
    action: Action

    def get_action(self):
        return self.action


# observation as received from the robot
RawObservation = dict[str, Any]
Observation = dict[str, Any]

@dataclass
class TimedObservation(TimedData):
    observation: RawObservation
    must_go: bool = False

    def get_observation(self):
        return self.observation


@dataclass
class LocalPolicyConfig:
    """Configuration for the local policy client."""
    
    config_path: str = field(default="")  # 添加默认值
    checkpoint_dir: str = field(default="")  # 添加默认值
    seed: int = field(default=-1)
    policy_type: str = field(default="pi0")
    prompt: str = field(default="place the wooden block into the bowl")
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
class PolicyServerConfig:
    """Configuration for PolicyServer.

    This class defines all configurable parameters for the PolicyServer,
    including networking settings and action chunking specifications.
    """

    #policy configuration
    # checkpoint_dir:str = field(default="", metadata={"help": "The directory containing the model checkpoints"})
    # config_path:str= field(default="", metadata={"help": "Path to the configuration file for the robot and task"})
    # seed:  int = field(default=-1, metadata={"help": " Random seed for reproducibility"})

    # Networking configuration
    host: str = field(default="localhost", metadata={"help": "Host address to bind the server to"})
    port: int = field(default=8080, metadata={"help": "Port number to bind the server to"})

    # Timing configuration
    fps: int = field(default=DEFAULT_FPS, metadata={"help": "Frames per second"})
    inference_latency: float = field(
        default=DEFAULT_INFERENCE_LATENCY, metadata={"help": "Target inference latency in seconds"}
    )

    obs_queue_timeout: float = field(
        default=DEFAULT_OBS_QUEUE_TIMEOUT, metadata={"help": "Timeout for observation queue in seconds"}
    )

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.port < 1 or self.port > 65535:
            raise ValueError(f"Port must be between 1 and 65535, got {self.port}")

        if self.environment_dt <= 0:
            raise ValueError(f"environment_dt must be positive, got {self.environment_dt}")

        if self.inference_latency < 0:
            raise ValueError(f"inference_latency must be non-negative, got {self.inference_latency}")

        if self.obs_queue_timeout < 0:
            raise ValueError(f"obs_queue_timeout must be non-negative, got {self.obs_queue_timeout}")

    @classmethod
    def from_dict(cls, config_dict: dict) -> "PolicyServerConfig":
        """Create a PolicyServerConfig from a dictionary."""
        return cls(**config_dict)

    @property
    def environment_dt(self) -> float:
        """Environment time step, in seconds"""
        return 1 / self.fps

    def to_dict(self) -> dict:
        """Convert the configuration to a dictionary."""
        return {
            "host": self.host,
            "port": self.port,
            "fps": self.fps,
            "environment_dt": self.environment_dt,
            "inference_latency": self.inference_latency,
        }



class PolicyServer(services_pb2_grpc.AsyncInferenceServicer):
    prefix = "pi0_policy_server"
    logger = get_logger(prefix)

    def __init__(self, config: PolicyServerConfig):
        self.config = config
        self.shutdown_event = threading.Event()

        # FPS measurement
        self.fps_tracker = FPSTracker(target_fps=config.fps)

        self.observation_queue = Queue(maxsize=1)

        self._predicted_timesteps_lock = threading.Lock()
        self._predicted_timesteps = set()

        self.last_processed_obs = None

        # Attributes will be set by SendPolicyInstructions
        self.device = None
        self.policy_type = None
        self.lerobot_features = None
        self.actions_per_chunk = None
        self.policy = None

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    @property
    def policy_image_features(self):
        return self.policy.config.image_features

    def _reset_server(self) -> None:
        """Flushes server state when new client connects."""
        # only running inference on the latest observation received by the server
        self.shutdown_event.set()
        self.observation_queue = Queue(maxsize=1)

        with self._predicted_timesteps_lock:
            self._predicted_timesteps = set()

    def Ready(self, request, context):  # noqa: N802
        client_id = context.peer()
        self.logger.info(f"Client {client_id} connected and ready")
        self._reset_server()
        self.shutdown_event.clear()

        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        """Receive policy instructions from the robot client"""
        if not self.running:
            self.logger.warning("Server is not running. Ignoring policy instructions.")
            return services_pb2.Empty()
        
        if self.policy is not None:
            self.logger.warning("Policy is running. Ignoring policy instructions.")
            return services_pb2.Empty()

        client_id = context.peer()

        policy_specs = pickle.loads(request.data)  # nosec

        if not isinstance(policy_specs, LocalPolicyConfig):
            raise TypeError(f"Policy specs must be a RemotePolicyConfig. Got {type(policy_specs)}")

   

        #修改成适配pi0
        self.prompt = policy_specs.prompt
        self.checkpoint_dir =policy_specs.checkpoint_dir
        self.task_config = get_task_config(policy_specs.config_path)
        self.actions_per_chunk = policy_specs.actions_per_chunk
        self.seed = policy_specs.seed

         # pi0, pi05, etc.
 

        self.logger.info(
            f"Receiving policy instructions from {client_id} | "
            f"Policy type: {policy_specs.policy_type} | "
            f"Pretrained name or path: {policy_specs.checkpoint_dir} | "
            f"Actions per chunk: {self.actions_per_chunk} | "
            f"Prompt: {policy_specs.prompt} | "
            f"Num steps: {policy_specs.num_steps} |"
            f"Camera Names: {policy_specs.camera_names}"
        )

        if self.seed >= 0:
            set_seed(self.seed)

        start = time.perf_counter()
        sample_kwargs = {"num_steps": policy_specs.num_steps}
        self.policy = create_trained_policy(get_config(self.task_config), \
                        self.checkpoint_dir,sample_kwargs=sample_kwargs, default_prompt= self.prompt if self.prompt else None)
        
        #跑一个dummy输入启动
        camera_names = policy_specs.camera_names


        image_dict = {}
        qpos = np.random.rand(14)
        for camera_name in camera_names:
            image_dict[f"observation/{camera_name}"] = np.random.rand(480,640,3)
        observation = {"qpos": np.array(qpos), "images": image_dict}

        obs = {"observation/state": observation["qpos"], "prompt": self.prompt} | observation["images"]
        action_chunk = self.policy.infer(obs)["actions"]

        end = time.perf_counter()

        self.logger.info(f"Time taken to put policy on {self.device}: {end - start:.4f} seconds")

        return services_pb2.Empty()

    def SendObservations(self, request_iterator, context):  # noqa: N802
        """Receive observations from the robot client"""
        client_id = context.peer()
        self.logger.debug(f"Receiving observations from {client_id}")

        receive_time = time.time()  # comparing timestamps so need time.time()
        start_deserialize = time.perf_counter()
        received_bytes = receive_bytes_in_chunks(
            request_iterator, None, self.shutdown_event, self.logger
        )  # blocking call while looping over request_iterator
        timed_observation = pickle.loads(received_bytes)  # nosec
        deserialize_time = time.perf_counter() - start_deserialize

        self.logger.debug(f"Received observation #{timed_observation.get_timestep()}")

        obs_timestep = timed_observation.get_timestep()
        obs_timestamp = timed_observation.get_timestamp()

        # Calculate FPS metrics
        fps_metrics = self.fps_tracker.calculate_fps_metrics(obs_timestamp)

        self.logger.info(
            f"Received observation #{obs_timestep} | "
            f"Avg FPS: {fps_metrics['avg_fps']:.2f} | "  # fps at which observations are received from client
            f"Target: {fps_metrics['target_fps']:.2f} | "
            f"One-way latency: {(receive_time - obs_timestamp) * 1000:.2f}ms"
        )
 
        self.logger.debug(
            f"Server timestamp: {receive_time:.6f} | "
            f"Client timestamp: {obs_timestamp:.6f} | "
            f"Deserialization time: {deserialize_time:.6f}s"
        )


        flag = self._enqueue_observation(timed_observation)
        print(f"⚠️ Enqueue observation:{flag}, queue size:{self.observation_queue.qsize()}")

        if flag:
            self.logger.info(f"Observation #{obs_timestep} has been filtered out")

        return services_pb2.Empty()


    def GetActions(self, request, context):
        import traceback
        try:
            print("🚀 [DEBUG] ===== Entered GetActions() =====")
            print("📥 [DEBUG] Incoming request object:", request)
            print(f"⚠️ Queue size:{self.observation_queue.qsize()}")
            # ====== 原始业务逻辑 ======
            client_id = context.peer()
            self.logger.debug(f"Client {client_id} connected for action streaming")
            
            getactions_starts = time.perf_counter()
            obs = self.observation_queue.get(timeout=self.config.obs_queue_timeout)
            self.logger.info(
                f"Running inference for observation #{obs.get_timestep()} (must_go: {obs.must_go})"
            )

            with self._predicted_timesteps_lock:
                self._predicted_timesteps.add(obs.get_timestep())

            start_time = time.perf_counter()
            action_chunk = self._predict_action_chunk(obs)
            
     
            inference_time = time.perf_counter() - start_time

            start_time = time.perf_counter()
            actions_bytes = pickle.dumps(action_chunk)  # nosec
            serialize_time = time.perf_counter() - start_time


            self.logger.info(
                f"Action chunk #{obs.get_timestep()} generated | "
                f"Total time: {(inference_time + serialize_time) * 1000:.2f}ms"
            )

            self.logger.debug(
                f"Action chunk #{obs.get_timestep()} generated | "
                f"Inference time: {inference_time:.2f}s |"
                f"Serialize time: {serialize_time:.2f}s |"
                f"Total time: {inference_time + serialize_time:.2f}s"
            )

            time.sleep(
                max(0, self.config.inference_latency - max(0, time.perf_counter() - getactions_starts))
            )  # sleep controls inference latency
            # ====== 业务逻辑结束 ======

            # 🛠️ 检查返回数据类型
            print("📦 [DEBUG] Type of actions_bytes:", type(actions_bytes))
            if actions_bytes is None:
                raise ValueError("❌ [ERROR] actions_bytes is None — you must return a bytes object!")
            if isinstance(actions_bytes, str):
                raise TypeError("❌ [ERROR] actions_bytes is a string — it must be bytes!")
            if not isinstance(actions_bytes, (bytes, bytearray)):
                raise TypeError(f"❌ [ERROR] actions_bytes must be bytes or bytearray, got {type(actions_bytes)}")

            print("📏 [DEBUG] Length of actions_bytes:", len(actions_bytes))

            # ✅ 构造 protobuf 响应对象
            #response = services_pb2.Actions(data=actions_bytes)
             # Create and return the action chunk
            actions = services_pb2.Actions(data=actions_bytes)
            print("✅ [DEBUG] Successfully created Actions response.")
            print(f"Actions length:{len(action_chunk)}, first_action_timestep = {action_chunk[0].get_timestep()}, action shape={action_chunk[0].get_action().shape}")

            print("🚀 [DEBUG] ===== Leaving GetActions() =====")
            return actions

        except Exception as e:
            print("❌ [ERROR] Exception in GetActions():", str(e))
            traceback.print_exc()

            # 通知客户端是服务端错误
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Server-side error in GetActions: {e}")

            # 返回一个安全的空响应
            return services_pb2.Empty()

    # def GetActions(self, request, context):  # noqa: N802
    #     """Returns actions to the robot client. Actions are sent as a single
    #     chunk, containing multiple actions."""
       
    #     client_id = context.peer()
    #     self.logger.debug(f"Client {client_id} connected for action streaming")

    #     # Generate action based on the most recent observation and its timestep
    #     try:
    #         getactions_starts = time.perf_counter()
    #         obs = self.observation_queue.get(timeout=self.config.obs_queue_timeout)
    #         pdb.set_trace()
    #         self.logger.info(
    #             f"Running inference for observation #{obs.get_timestep()} (must_go: {obs.must_go})"
    #         )

    #         with self._predicted_timesteps_lock:
    #             self._predicted_timesteps.add(obs.get_timestep())

    #         start_time = time.perf_counter()
    #         action_chunk = self._predict_action_chunk(obs)
            
     
    #         inference_time = time.perf_counter() - start_time

    #         start_time = time.perf_counter()
    #         actions_bytes = pickle.dumps(action_chunk)  # nosec
    #         serialize_time = time.perf_counter() - start_time

    #         # Create and return the action chunk
    #         actions = services_pb2.Actions(data=actions_bytes)

    #         self.logger.info(
    #             f"Action chunk #{obs.get_timestep()} generated | "
    #             f"Total time: {(inference_time + serialize_time) * 1000:.2f}ms"
    #         )

    #         self.logger.debug(
    #             f"Action chunk #{obs.get_timestep()} generated | "
    #             f"Inference time: {inference_time:.2f}s |"
    #             f"Serialize time: {serialize_time:.2f}s |"
    #             f"Total time: {inference_time + serialize_time:.2f}s"
    #         )

    #         time.sleep(
    #             max(0, self.config.inference_latency - max(0, time.perf_counter() - getactions_starts))
    #         )  # sleep controls inference latency

    #         return actions

    #     except Empty:  # no observation added to queue in obs_queue_timeout
    #         return services_pb2.Empty()

    #     except Exception as e:
    #         self.logger.error(f"Error in StreamActions: {e}")

    #         return services_pb2.Empty()

    def _obs_sanity_checks(self, obs: TimedObservation, previous_obs: TimedObservation) -> bool:
        """Check if the observation is valid to be processed by the policy"""
        with self._predicted_timesteps_lock:
            predicted_timesteps = self._predicted_timesteps
        if obs.get_timestep() in predicted_timesteps:
            self.logger.debug(f"Skipping observation #{obs.get_timestep()} - Timestep predicted already!")
            return False

        elif observations_similar(obs, previous_obs):
            self.logger.debug(
                f"Skipping observation #{obs.get_timestep()} - Observation too similar to last obs predicted!"
            )
            return False

        else:
            return True

    def _enqueue_observation(self, obs: TimedObservation) -> bool:
        """Enqueue an observation if it must go through processing, otherwise skip it.
        Observations not in queue are never run through the policy network"""

        if (
            obs.must_go
            or self.last_processed_obs is None
            or self._obs_sanity_checks(obs, self.last_processed_obs)
        ):
            last_obs = self.last_processed_obs.get_timestep() if self.last_processed_obs else "None"
            self.logger.debug(
                f"Enqueuing observation. Must go: {obs.must_go} | Last processed obs: {last_obs}"
            )

            # If queue is full, get the old observation to make room
            if self.observation_queue.full():
                # pops from queue
                _ = self.observation_queue.get_nowait()
                self.logger.debug("Observation queue was full, removed oldest observation")

            # Now put the new observation (never blocks as queue is non-full here)
            self.observation_queue.put(obs)
            return True

        return False

    def _time_action_chunk(self, t_0: float, action_chunk: list[np.ndarray], i_0: int) -> list[TimedAction]:
        """Turn a chunk of actions into a list of TimedAction instances,
        with the first action corresponding to t_0 and the rest corresponding to
        t_0 + i*environment_dt for i in range(len(action_chunk))
        """
        return [
            TimedAction(timestamp=t_0 + i * self.config.environment_dt, timestep=i_0 + i, action=action)
            for i, action in enumerate(action_chunk)
        ]

    def _prepare_observation(self, observation_t: TimedObservation):
        """
        Prepare observation, ready for policy inference.
        E.g.: To keep observation sampling rate high (and network packet tiny) we send int8 [0,255] images from the
        client and then convert them to float32 [0,1] images here, before running inference.
        """
        obs = observation_t.get_observation()
        observation = {"observation/state": obs["qpos"], "prompt": self.prompt} | obs["images"]

        return observation

    def _get_action_chunk(self, observation) -> np.ndarray:
        """Get an action chunk from the policy. The chunk contains only"""
        """Perform a single inference step using the trained policy."""
        #inference
        action_chunk = self.policy.infer(observation)["actions"]

        chunk_size_predict = action_chunk.shape[0]
        state_dim = action_chunk.shape[1]

        # if chunk.ndim != 3:
        #     chunk = chunk.unsqueeze(0)  # adding batch dimension, now shape is (B, chunk_size, action_dim)

        return action_chunk

    def _predict_action_chunk(self, observation_t: TimedObservation) -> list[TimedAction]:
        """Predict an action chunk based on an observation"""
        inference_starts = time.perf_counter()

        """1. Prepare observation"""
        start_time = time.perf_counter()
        observation = self._prepare_observation(observation_t)
        preprocessing_time = time.perf_counter() - start_time

        self.last_processed_obs: TimedObservation = observation_t

        """2. Get action chunk"""
        start_time = time.perf_counter()
        action_array = self._get_action_chunk(observation)
        inference_time = time.perf_counter() - start_time

        """3. Post-inference processing"""
        start_time = time.perf_counter()

        action_chunk = self._time_action_chunk(
            observation_t.get_timestamp(), list(action_array), observation_t.get_timestep()
        )
        postprocessing_time = time.perf_counter() - start_time
        inference_stops = time.perf_counter()

        self.logger.info(
            f"Observation {observation_t.get_timestep()} |"
            f"Inference time: {1000 * (inference_stops - inference_starts):.2f}ms"
        )

        # full-process latency breakdown for debugging purposes
        self.logger.debug(
            f"Observation {observation_t.get_timestep()} | "
            f"Preprocessing time: {1000 * (preprocessing_time - inference_starts):.2f}ms | "
            f"Inference time: {1000 * (inference_time - preprocessing_time):.2f}ms | "
            f"Postprocessing time: {1000 * (postprocessing_time - inference_time):.2f}ms | "
            f"Total time: {1000 * (postprocessing_time - inference_starts):.2f}ms"
        )

        return action_chunk

    def stop(self):
        """Stop the server"""
        self._reset_server()
        self.logger.info("Server stopping...")


@draccus.wrap()
def serve(cfg: PolicyServerConfig):
    """Start the PolicyServer with the given configuration.

    Args:
        config: PolicyServerConfig instance. If None, uses default configuration.
    """
    logging.info(pformat(asdict(cfg)))

    # Create the server instance first
    policy_server = PolicyServer(cfg)

    # Setup and start gRPC server
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, server)
    server.add_insecure_port(f"{cfg.host}:{cfg.port}")

    policy_server.logger.info(f"PolicyServer started on {cfg.host}:{cfg.port}")
    server.start()

    server.wait_for_termination()

    policy_server.logger.info("Server terminated")


if __name__ == "__main__":
    serve()
