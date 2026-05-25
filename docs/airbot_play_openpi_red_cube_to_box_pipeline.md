# AIRBOT Play + OpenPI 技术记录

## 1. 目标与范围

本文档记录当前这套 AIRBOT Play 单臂系统在本机上的完整流程，包括：

- 环境依赖与目录结构
- 数据采集配置与指令
- 数据完整性检查
- `pi0.5 / pi05` 训练流程与指令
- 真机推理流程与指令
- 推理视频保存机制
- 我们实际遇到过的问题与解决办法

本文档基于当前机器上的真实可运行状态整理，不是纯官方原始状态。

---

## 2. 目录约定

- OpenPI 仓库：
  - `/workspace/openpi`
- AIRBOT data-collection 仓库：
  - `/workspace/airbot-data/data-collection`
- 采集配置：
  - `/workspace/configs/config_Play.local.yaml`
- LeRobot 数据缓存根目录：
  - `/cache/huggingface/lerobot`
- 当前任务数据集：
  - `/cache/huggingface/lerobot/red_cube_to_box_v1`
- 当前任务训练配置：
  - `/workspace/openpi/data/red_cube_to_box_v1/config.py`
- 当前任务 checkpoint：
  - `/workspace/openpi/checkpoints/1-1_red_cube_to_box_v1/red_cube_to_box_v1_pi05_lora`

宿主机对应路径为：

- `/mnt/data/home/yqy/pi05_docker/workspace/openpi`
- `/mnt/data/home/yqy/pi05_docker/cache/huggingface/lerobot`

---

## 3. 当前硬件与任务

### 3.1 机器人

- 机器人类型：AIRBOT Play 单臂
- 控制总线：
  - follower：`can_left`
  - leader：`can0`

### 3.2 相机

采集使用 RealSense，按序列号绑定：

- 环境相机 `base_0_rgb`
  - 序列号：`141722074891`
  - 分辨率：`848x480`
  - FPS：`30`
- 腕部相机 `left_wrist_0_rgb`
  - 序列号：`213722070200`
  - 分辨率：`640x480`
  - FPS：`30`

注意：

- 采集阶段走的是 `lerobot_play + RealSense` 路线，按序列号绑定。
- 推理阶段走的是 `openpi/examples/airbot` 这条 `_ah` 路线，底层相机读取走 `airbot-data-collection + V4L2`。
- 因为本机 `/dev/video4` 和 `/dev/video10` 实际输出是 `YUYV` 而不是 `MJPEG`，本地代码已经改成按 `YUYV` 解码。

### 3.3 当前任务

- 任务名：
  - `pick up the red cube and place it into the box`
- 数据集名：
  - `red_cube_to_box_v1`

---

## 4. 环境依赖

## 4.1 统一运行方式

所有命令默认在 Docker 容器 `airbot-pi05` 内执行：

```bash
sudo docker exec -it airbot-pi05 bash
```

---

## 4.2 数据采集环境

采集使用 conda 环境 `lerobot`：

```bash
source /workspace/miniforge3/bin/activate
conda activate lerobot
```

当前环境特点：

- Python：`3.12`
- 采集入口：
  - `python -m lerobot_play.record`

---

## 4.3 训练 / 推理环境

训练与推理使用 OpenPI 本地虚拟环境：

- `.python-version`：
  - `3.12`
- 环境目录：
  - `/workspace/openpi/.venv`

进入方式：

```bash
cd /workspace/openpi
source .venv/bin/activate
```

### 为什么必须是 Python 3.12

我们本地安装的硬件 wheel 是：

- `airbot_hardware_py-0.2.8-cp312-cp312-manylinux_2_39_x86_64.whl`

它只能装到 `cp312` 环境，不能装到 `py311`。

---

## 4.4 OpenPI 环境安装 / 修复命令

当前可工作的安装方式如下：

```bash
cd /workspace/openpi

uv venv --python 3.12 .venv
source .venv/bin/activate

GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

uv pip install /workspace/sdk_pkgs/lerobot_play_1.0.3-beta/x86/noble/airbot_hardware_py-0.2.8-cp312-cp312-manylinux_2_39_x86_64.whl
uv pip install -e /workspace/airbot-data/data-collection"[all]" -i https://pypi.mirrors.ustc.edu.cn/simple
```

### 额外修复过的关键依赖

#### 1. `PyTurboJPEG`

因为容器里的 `libjpeg-turbo` 是 `2.x`，而 `PyTurboJPEG 2.x` 要求 `libjpeg-turbo >= 3.0`，所以必须降级：

```bash
uv pip install "PyTurboJPEG==1.8.3"
```

#### 2. `wandb`

网页给出的 API key 是新格式 `wandb_v1_...`，旧版 `wandb` 不接受，所以升级到新版：

```bash
uv pip install -U "wandb>=0.22.3"
```

当前我们实际已用到的版本：

- `wandb==0.26.1`

注意：

- 在这个 `.venv` 里不要再直接用系统 `pip install ...`
- 统一使用：

```bash
uv pip install ...
```

---

## 5. 数据采集配置

当前正式采集配置文件：

- `/workspace/configs/config_Play.local.yaml`

当前内容对应的核心参数为：

```yaml
robot:
  type: airbot_play_follower
  port: can_left
  cameras:
    base_0_rgb:
      type: realsense
      serial_number_or_name: "141722074891"
      width: 848
      height: 480
      fps: 30
      color_mode: RGB
      use_depth: false
    left_wrist_0_rgb:
      type: realsense
      serial_number_or_name: "213722070200"
      width: 640
      height: 480
      fps: 30
      color_mode: RGB
      use_depth: false

teleop:
  type: airbot_play_with_E2_leader
  port: can0

run:
  fps: 10
  display_data: false
  num_episodes: 100
  episode_time_sec: 30
  reset_time_sec: 5
  single_task: "pick up the red cube and place it into the box"

dataset:
  repo_id: red_cube_to_box_v1
  video: true
  num_image_writer_processes: 0
  num_image_writer_threads_per_camera: 4
  video_encoding_batch_size: 1
  push_to_hub: false
```

---

## 6. 数据采集命令

```bash
source /workspace/miniforge3/bin/activate
conda activate lerobot
python -m lerobot_play.record --yaml /workspace/configs/config_Play.local.yaml
```

### 采集阶段建议

- 盒子位置基本固定
- 红色立方体小范围变化
- 干扰方块少量分阶段加入
- 先保证抓放动作稳定，再追求复杂场景泛化

---

## 7. 数据完整性与质量

## 7.1 当前 `red_cube_to_box_v1` 数据集

已经核验通过，当前统计为：

- episode 数量：`100`
- 总帧数：`13444`
- 采样频率：`10 fps`
- 相机特征：
  - `observation.images.base_0_rgb`
  - `observation.images.left_wrist_0_rgb`
- 状态维度：`7`
- 动作维度：`7`
- 任务文本：
  - `pick up the red cube and place it into the box`

平均每条轨迹约：

- `134.44` 帧
- 约 `13.4 s`

质量判断：

- 结构完整，可训练
- 主视角清楚
- 腕视角对“放进盒子”很有帮助

---

## 8. 训练配置

当前训练配置文件：

- `/workspace/openpi/data/red_cube_to_box_v1/config.py`

关键参数：

```python
TASK_NAME = "red_cube_to_box_v1"
ROBOT_TYPE = "1-1"

CAMERA_TOPICS = {
    "base_0_rgb": "observation.images.base_0_rgb",
    "left_wrist_0_rgb": "observation.images.left_wrist_0_rgb",
}

FPS = 10
DELTA_ACTION_MASK = (6, -1)

BASE_MODEL = "pi05"
USING_LORA = True
OVER_WRITE = True
EXP_NAME = "red_cube_to_box_v1_pi05_lora"

BATCH_SIZE = 4
NUM_WORKERS = 2
NUM_TRAIN_STEPS = 20_000
LOG_INTERVAL = 50
SAVE_INTERVAL = 1000
KEEP_PERIOD = 5000
RESUME = False
LOG_METHOD = "wandb"
FSDP_DEVICES = 1
```

---

## 9. 训练前环境变量

每次训练前都要先设置：

```bash
cd /workspace/openpi
source .venv/bin/activate

export HF_HOME=/cache/huggingface
export LD_LIBRARY_PATH=/opt/cudnn8/nvidia/cudnn/lib:${LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=0
export JAX_PLATFORMS=cuda
unset XLA_PYTHON_CLIENT_PREALLOCATE
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
```

### 为什么要用 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`

我们实际试过：

- `XLA_PYTHON_CLIENT_PREALLOCATE=false`
- 小 batch

仍然容易 OOM。当前这台机器上，按官方思路设：

```bash
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
```

更稳定。

---

## 10. 训练前冒烟与正式训练

### 10.1 计算 norm stats（小样本冒烟）

```bash
python examples/airbot/compute_norm_stats.py \
  --config-path data/red_cube_to_box_v1/config.py \
  --max-frames 512
```

### 10.2 计算完整 norm stats

```bash
python examples/airbot/compute_norm_stats.py \
  --config-path data/red_cube_to_box_v1/config.py
```

norm stats 输出目录：

- `/workspace/openpi/assets/1-1_red_cube_to_box_v1/red_cube_to_box_v1`

### 10.3 启动训练

```bash
python examples/airbot/airbot_train.py \
  --config-path data/red_cube_to_box_v1/config.py 2>&1 | tee train_red_cube_to_box_v1.log
```

当前训练日志文件：

- `/workspace/openpi/train_red_cube_to_box_v1.log`

---

## 11. W&B 实时曲线

当前已经改成在线记录：

- `LOG_METHOD = "wandb"`
- `airbot_train.py` 中 `wandb.init(..., mode="online")`

首次登录：

```bash
cd /workspace/openpi
source .venv/bin/activate
wandb login --relogin
```

然后粘贴网页提供的 API key。

注意：

- 旧版 `wandb` 只接受 40 位旧 token
- 新版网页给的是 `wandb_v1_...`
- 因此必须先升级 `wandb`

---

## 12. 当前训练结果

当前任务 `red_cube_to_box_v1` 已训练完成，checkpoint 完整：

- `/workspace/openpi/checkpoints/1-1_red_cube_to_box_v1/red_cube_to_box_v1_pi05_lora/5000`
- `/workspace/openpi/checkpoints/1-1_red_cube_to_box_v1/red_cube_to_box_v1_pi05_lora/10000`
- `/workspace/openpi/checkpoints/1-1_red_cube_to_box_v1/red_cube_to_box_v1_pi05_lora/15000`
- `/workspace/openpi/checkpoints/1-1_red_cube_to_box_v1/red_cube_to_box_v1_pi05_lora/19999`

推荐默认使用：

- `19999`

---

## 13. 真机推理配置

### 13.1 当前 `robot_config.py`

文件：

- `/workspace/openpi/examples/airbot/robot_config.py`

当前单臂配置：

```python
robot_groups = ["left"]
robot_interface = ["can_left"]
camera_names = ["base_0_rgb", "left_wrist_0_rgb"]
camera_index = [4, 10]

init_pos = [[
    0.0,
    0.0,
    0.0,
    0.01,
    0.0,
    -0.02,
    0.0,
]]
```

这里的 `init_pos` 已经按当前数据起点节奏做过收回，避免推理一开始被快速送到目标附近再慢慢退回来。

### 13.2 当前推理脚本的关键执行参数

文件：

- `/workspace/openpi/examples/airbot/airbot_inference_sync_ah.py`

当前关键参数：

```python
step_rate = 10
step_length = [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.005]
interpolate = True
chunk_size_execute = 35
```

当前速度档逻辑：

- reset / 回初始位：`slow`
- 真正开始推理执行动作：`fast`

这是在“安全”和“不要过慢”之间的折中。

---

## 14. 当前推理命令

使用最终 checkpoint `19999`：

```bash
cd /workspace/openpi
source .venv/bin/activate

export HF_HOME=/cache/huggingface
export LD_LIBRARY_PATH=/opt/cudnn8/nvidia/cudnn/lib:${LD_LIBRARY_PATH}

python examples/airbot/airbot_inference_sync_ah.py \
  --prompt "pick up the red cube and place it into the box" \
  policy-config:local-policy-config \
  --policy-config.config-path data/red_cube_to_box_v1 \
  --policy-config.checkpoint-dir checkpoints/1-1_red_cube_to_box_v1/red_cube_to_box_v1_pi05_lora/19999
```

使用 `10000` checkpoint：

```bash
python examples/airbot/airbot_inference_sync_ah.py \
  --prompt "pick up the red cube and place it into the box" \
  policy-config:local-policy-config \
  --policy-config.config-path data/red_cube_to_box_v1 \
  --policy-config.checkpoint-dir checkpoints/1-1_red_cube_to_box_v1/red_cube_to_box_v1_pi05_lora/10000
```

---

## 15. 当前推理链的本地代码改动

## 15.1 单臂动作维度裁剪

`pi05` 模型内部动作维度是 `32`，而单臂真实执行只需要 `7` 维。  
因此当前推理脚本里会自动记录并裁剪：

- `Cropping model action dim from 32 to robot action dim 7`

这一步是当前本地推理正常工作的必要桥接。

## 15.2 V4L2 相机改为 `YUYV`

本机 `/dev/video4` 和 `/dev/video10` 实际输出不是 `MJPEG`，而是 `YUYV`。  
因此：

- `play_operator_ah.py` 里已显式设置：
  - `pixel_format="YUYV"`
- `v4l2.py` 已支持：
  - `PixelFormat.YUYV`
  - `ImageCoder.yuyv2bgr(...)`

否则会报：

- `Not a JPEG file: starts with ...`

## 15.3 推理自动录视频

当前每次按 `Enter` 开始一次推理时，会自动保存两路视频：

- `base_0_rgb.mp4`
- `left_wrist_0_rgb.mp4`

输出目录：

- `/workspace/openpi/inference_videos/red_cube_to_box_v1/<timestamp>_episode_000/`

---

## 16. 推理视频

当前已经保存了 5 次推理的视频目录：

- `20260501_061703_episode_000`
- `20260501_062528_episode_000`
- `20260501_063319_episode_000`
- `20260501_064058_episode_000`
- `20260501_064838_episode_000`

后面又做了 30 秒加速版：

- 第一轮：`*_30s.mp4`
- 第二轮：`*_30s_retry.mp4`

其中 2 个原始视频本身损坏，因此对应那一路的加速版无法生成：

- `20260501_061703_episode_000/base_0_rgb.mp4`
- `20260501_063319_episode_000/left_wrist_0_rgb.mp4`

---

## 17. 我们遇到过的实际问题与修复

## 17.1 采集 / 推理生成的视频没有权限

现象：

- 视频由 `root:root` 创建
- VS Code / 宿主机用户 `yqy` 不能直接改或看

原因：

- 容器内 root 写文件
- 某些目录 / 文件 ACL mask 被压掉

常用修复：

```bash
sudo setfacl -R -m u:yqy:rwX,m:rwX /mnt/data/home/yqy/pi05_docker/cache/huggingface/lerobot
sudo setfacl -R -m u:yqy:rwX,m:rwX /mnt/data/home/yqy/pi05_docker/workspace/openpi/inference_videos
```

或者直接改属主：

```bash
sudo chown -R yqy:yqy /mnt/data/home/yqy/pi05_docker/workspace/openpi/inference_videos
```

---

## 17.2 `torchcodec` 与 `torch` 不兼容

现象：

- `compute_norm_stats.py` 时报：
  - `ImportError: cannot import name 'register_fake' from torch.library`

原因：

- 当前 `torchcodec` 和 `torch==2.2.2` 不兼容

修复：

```bash
python -m pip uninstall -y torchcodec
```

让 `lerobot` 自动回退到 `pyav` 后端。

---

## 17.3 训练 OOM

现象：

- `RESOURCE_EXHAUSTED: Out of memory`

处理思路：

- 调整 `BATCH_SIZE`
- 使用：
  - `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`

---

## 17.4 Orbax checkpoint 保存失败

现象：

- 训练在 `1000` step 保存 checkpoint 时崩溃
- 报：
  - `module 'orbax.checkpoint.future' has no attribute 'CommitFutureAwaitingContractedSignals'`

修复：

文件：

- `/workspace/openpi/src/openpi/training/checkpoints.py`

当前已兼容：

- 旧版 `future.CommitFutureAwaitingContractedSignals`
- 新版内部 `future_impl.CommitFutureAwaitingContractedSignals`
- fallback 到 `future_impl.CommitFuture`

---

## 17.5 `wandb` 无法接受 API key

现象：

- `ValueError: API key must be 40 characters long`

原因：

- 本地 `wandb` 太旧
- 网页给的是新格式 `wandb_v1_...`

修复：

```bash
uv pip install -U "wandb>=0.22.3"
wandb login --relogin
```

---

## 17.6 `PyTurboJPEG` 与系统 `libjpeg-turbo` 不兼容

现象：

- `PyTurboJPEG 2.0 requires libjpeg-turbo 3.0 or later`

原因：

- 容器里只有 `libjpeg-turbo 2.x`

修复：

```bash
uv pip install "PyTurboJPEG==1.8.3"
```

---

## 17.7 `_ah` 推理初期相机解码报 JPEG 错误

现象：

- `Not a JPEG file: starts with ...`

原因：

- V4L2 默认按 `MJPEG` 解码
- 本机相机节点实际输出 `YUYV`

修复：

- `play_operator_ah.py` 中相机配置显式设成 `YUYV`
- `v4l2.py` 补充 `YUYV` 解码逻辑

---

## 17.8 电机 1 初始化偶发失败

现象：

- `SocketcanComm[M_1] strong write error: 14, Bad address`
- `Motor 1 init failed, expected 38 params, got 37`

原因：

- `can_left` 上电机 1 初始化阶段偶发通信异常

特征：

- 失败发生在真正推理 / 采集开始前
- 卡在 `self.arm.init(...)`

处理建议：

1. 退出当前进程
2. 确保没有别的程序占 `can_left`
3. 从臂断电重上电
4. 等 5 到 10 秒
5. 重新运行

---

## 17.9 `record.py` 的 `stop_flag` 二次报错

现象：

- 原始连接失败后又报：
  - `UnboundLocalError: cannot access local variable 'stop_flag'`

原因：

- `robot.connect()` 失败时，`stop_flag` 尚未创建

这不是根因，只是 `record.py` 的清理路径 bug。

---

## 17.10 推理出现“先快靠近，再慢退，再重新抓”

排查结论：

- 不主要是 `250Hz` 控制环和 `10Hz` 推理频率本身不一致
- 更关键的是：
  1. 推理起点姿态和训练数据起点不一致
  2. `move_to_joint_pos()` 的节拍实现有问题，reset 段偏快
  3. 推理执行段开启了 `interpolate=True` 且步长很小

当前处理：

- `robot_config.py` 的 `init_pos` 已改得更接近真实数据起点
- 推理执行速度档改成：
  - reset：`slow`
  - sampling：`fast`

---

## 18. 当前本地改动文件清单

与官方原始示例相比，当前本机为了跑通完整流程，已经实际改动过这些关键文件：

- `/workspace/openpi/.python-version`
  - 固定为 `3.12`
- `/workspace/openpi/data/red_cube_to_box_v1/config.py`
  - 新任务训练配置
- `/workspace/openpi/examples/airbot/robot_config.py`
  - 单臂配置、相机索引、`init_pos`
- `/workspace/openpi/examples/airbot/play_operator_ah.py`
  - `YUYV` 相机配置、推理视频录制入口
- `/workspace/openpi/examples/airbot/airbot_inference_sync_ah.py`
  - 单臂动作裁剪、reset 逻辑、速度档、录制逻辑
- `/workspace/openpi/examples/airbot/airbot_train.py`
  - `wandb online`
- `/workspace/openpi/src/openpi/training/checkpoints.py`
  - Orbax 兼容修补
- `/workspace/airbot-data/data-collection/airbot_data_collection/common/devices/cameras/v4l2.py`
  - `YUYV` 解码与视频写盘

---

## 19. 当前推荐的最短工作流

### 19.1 采集

```bash
source /workspace/miniforge3/bin/activate
conda activate lerobot
python -m lerobot_play.record --yaml /workspace/configs/config_Play.local.yaml
```

### 19.2 计算统计

```bash
cd /workspace/openpi
source .venv/bin/activate

export HF_HOME=/cache/huggingface
export LD_LIBRARY_PATH=/opt/cudnn8/nvidia/cudnn/lib:${LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=0
export JAX_PLATFORMS=cuda
unset XLA_PYTHON_CLIENT_PREALLOCATE
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9

python examples/airbot/compute_norm_stats.py \
  --config-path data/red_cube_to_box_v1/config.py
```

### 19.3 训练

```bash
python examples/airbot/airbot_train.py \
  --config-path data/red_cube_to_box_v1/config.py 2>&1 | tee train_red_cube_to_box_v1.log
```

### 19.4 推理

```bash
python examples/airbot/airbot_inference_sync_ah.py \
  --prompt "pick up the red cube and place it into the box" \
  policy-config:local-policy-config \
  --policy-config.config-path data/red_cube_to_box_v1 \
  --policy-config.checkpoint-dir checkpoints/1-1_red_cube_to_box_v1/red_cube_to_box_v1_pi05_lora/19999
```

---

## 20. 当前默认产出

- 数据集：
  - `/cache/huggingface/lerobot/red_cube_to_box_v1`
- 训练日志：
  - `/workspace/openpi/train_red_cube_to_box_v1.log`
- 训练曲线：
  - W&B 在线页面
- checkpoint：
  - `/workspace/openpi/checkpoints/1-1_red_cube_to_box_v1/red_cube_to_box_v1_pi05_lora/19999`
- 推理原始视频：
  - `/workspace/openpi/inference_videos/red_cube_to_box_v1/.../*.mp4`
- 推理 30 秒加速版：
  - 同目录下 `*_30s.mp4` 和 `*_30s_retry.mp4`

