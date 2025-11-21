from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download
from openpi.airbot.airbot_data_config import get_config
from openpi.airbot.airbot_data_config import get_task_config

from openpi.policies.policy import Policy
from openpi.policies.policy_config import create_trained_policy

import numpy as np
import pdb
import logging
import time

import os


os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]="0.9"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"]="platform"
# 关闭 JAX 的 traceback 过滤
os.environ["JAX_TRACEBACK_FILTERING"] = "off"

#config = _config.get_config("pi05_droid")
checkpoint_dir = "/home/cytham/workspace/gitlab/openpi/checkpoints/ptk_place_blocks/pi05/40000/"
config_path = "/home/cytham/workspace/gitlab/openpi/data/ptk_place_blocks_pi05"
prompt = "pick all the blocks and place them into the plate with the gripper"

task_config = get_task_config(config_path)
pdb.set_trace()
policy = create_trained_policy(get_config(task_config),\
                               checkpoint_dir, default_prompt=prompt if prompt else None)

pdb.set_trace()

camera_names = ["top_camera_0_rgb","left_wrist_0_rgb", "right_wrist_0_rgb"]


image_dict = {}
qpos = np.random.rand(14)
for camera_name in camera_names:
    image_dict[f"observation/{camera_name}"] = np.random.rand(480,640,3)
observation = {"qpos": np.array(qpos), "images": image_dict}
#pdb.set_trace()

obs = {"observation/state": observation["qpos"], "prompt": prompt} | observation["images"]

#服务器速度：110ms左右
while True:
    start_time = time.monotonic()
    print("Start inference...")
    action_chunk = policy.infer(obs)["actions"]
    print(f"Inference time: {time.monotonic() - start_time} s, action_chunk.shape: {action_chunk.shape}")


# Create a trained policy.
#policy = policy_config.create_trained_policy(config, checkpoint_dir)