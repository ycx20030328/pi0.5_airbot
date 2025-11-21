---
title: AIRBOT Play 数据采集子系统设计文档
authors: airbot team
status: Draft
last_update: 2025-09-10
---

## 背景与目标

本仓库基于 `lerobot` 框架，为 AIRBOT Play 和 AIRBOT PTK 机械臂提供开箱即用的数据采集能力。当前已有脚本示例：
- `tests/test_1f1_with_replay_record.py`：单臂 Play 机械臂录制
- `tests/test_PTK_record.py`：双臂 PTK 机械臂录制

为方便用户，提供两种启动方式：
- 命令行参数启动：`python -m lerobot_play.record --robot.* --teleop.* --dataset.* ...`
- YAML 配置启动：`python -m lerobot_play.record --yaml ./configs/play.yaml`

已确认的产品/实现约束：
- Robot/Teleop 通过注册工厂 `make_robot_from_config`、`make_teleoperator_from_config` 按 name 加载（来自各自模块的 `.../utils.py`）。
- 夹爪第 7 维映射采用固定线性映射与裁剪（不做可配）。
- 始终外部创建并传入 `dataset` 给 `record_loop`（保持第三方 `lerobot` 接口不变）。
- 若提供 `--yaml`，完全以 YAML 为准（不做 CLI 与 YAML 合并/覆盖）。
- 摄像头为可选；相机名称用户自定义；具体字段遵循 `lerobot` 相机配置定义。
- `display_data=false` 时不初始化 rerun，可视化完全关闭。
- 单轮异常：跳过并继续下一轮。
- 每轮结束均 `robot.return_zero()`。
- 不进行远端推送；`repo_id` 为本地目录名。
- Teleop 为必需（`lerobot.record.RecordConfig` 要求 teleop 或 policy 至少一项；本设计仅支持 teleop）。
- 动作转发线程频率维持约 250Hz（`sleep(0.004)`）。
- 采样 FPS 默认 30（相机取流限制）。

## 支持的机器人类型

### 1) AIRBOT Play（单臂）
- Robot: `airbot_play_follower`
- Teleop: `airbot_replay`
- 配置：单 CAN 端口（`can_port`）
- 动作特征：6 关节 + 1 末端执行器（`joints`, `eef`）
- 测试脚本：`tests/test_1f1_with_replay_record.py`

### 2) AIRBOT PTK（双臂）
- Robot: `airbot_PTK_follower`
- Teleop: `airbot_PTK_leader`
- 配置：双 CAN 端口（`left_arm_port`, `right_arm_port`）
- 动作特征：左臂 6 关节 + 1 末端执行器，右臂 6 关节 + 1 末端执行器（`left_joints`, `left_eef`, `right_joints`, `right_eef`）
- 测试脚本：`tests/test_PTK_record.py`

## 与上游 lerobot.record API 的契合点

参考 `py312` 环境下的 `lerobot/record.py`：
- `record_loop(robot, events, fps, dataset=None, teleop=None, policy=None, control_time_s=None, single_task=None, display_data=False)`
  - 存在 `fps` 与 `dataset.fps` 一致性校验，不一致会抛错。
  - 当 `display_data=True` 时会调用 `log_rerun_data`；本设计默认不启用。
- `RecordConfig(dataset=DatasetRecordConfig, robot=RobotConfig, teleop=TeleoperatorConfig|None, ...)`
- `DatasetRecordConfig` 关键字段：
  - `repo_id`, `fps`, `episode_time_s`, `reset_time_s`, `num_episodes`, `video`（是否编码视频）、
  - `num_image_writer_processes`, `num_image_writer_threads_per_camera`, `video_encoding_batch_size`, `push_to_hub` 等。
- `record(cfg)` 内部使用 `VideoEncodingManager(dataset)`、`hw_to_dataset_features(...)`、`LeRobotDataset.create(...)`，并在 `display_data=True` 时 `_init_rerun(...)`。

本方案中，我们在 `record.py` 完成：
- 封装 CLI/YAML → 内部构造 `robot`、`teleop`、`dataset` 并直接调用上游 `record_loop(...)`（非上游 `record(cfg)`）。
- 明确设置 `dataset.video`、`num_image_writer_threads_per_camera` 等与上游一致的命名与含义。

## 架构设计

### 模块与职责

- `src/lerobot_play/record.py`
  - 解析命令行或 YAML（两者互斥；提供 YAML 时忽略 CLI 其他参数）。
  - 构建 Cameras（可选多路）、Robot(Follower)、Teleop、Dataset（使用本地 `repo_id`）。
  - 初始化键盘事件，按需（当 `display_data=true`）初始化 rerun（默认关闭）。
  - 启动动作转发线程（Teleop → Robot）。
  - 按回合调度：调用 `lerobot.record.record_loop(...)` 录制阶段与重置阶段；异常本轮跳过，继续下一轮。
  - 每轮结束强制 `robot.return_zero()`；最终断开连接与清理资源。

- 工厂注册
  - Teleop：`lerobot_play.teleoperators.make_teleoperator_from_config(cfg)`
  - Robot：`lerobot_play.robots.make_robot_from_config(cfg)`
  - Camera：根据 `type`（`opencv`/`realsense` 等）构建对应 `lerobot` 相机配置对象；相机字典键名为用户自定义。

### 运行流程（Mermaid）

```mermaid
flowchart TD
  A[启动: 解析 CLI 或 YAML] --> B{配置合法?}
  B -- 否 --> Z[报错并退出]
  B -- 是 --> C[构建 Cameras (可选多路)]
  C --> D[make_robot_from_config]
  D --> E[make_teleoperator_from_config]
  E --> F[推导 dataset features]
  F --> G[创建 LeRobotDataset (本地 repo_id)]
  G --> H[init keyboard listener]
  H --> I{display_data?}
  I -- true --> I1[初始化 rerun]
  I -- false --> J[跳过 rerun]
  I1 --> J
  J --> K[连接 robot/teleop/相机]
  K --> L[启动动作转发线程]
  L --> M{for episode in N}
  M --> N1[record_loop(..., control_time_s)]
  N1 --> N2{重置/重录?}
  N2 -- 是 --> N1
  N2 -- 否 --> O[robot.return_zero()]
  O --> P[保存本轮数据]
  P --> Q{还有下一轮?}
  Q -- 是 --> M
  Q -- 否 --> R[优雅停止 & 断开连接]
```

### 线程模型

- 主线程：初始化、连接、录制调度。
- 动作转发线程：
  - 读取 `teleop.get_joint_pos()`；固定 gripper 第 7 维映射与裁剪；
  - 组装 `{"joints": action[:6], "eef": action[6]}` 并 `robot.send_action(...)`；
  - 频率约 250Hz（`sleep(0.004)`）；
  - 支持 `pause/stop` 控制与回合切换同步。

## 配置设计

### 1) 命令行参数

#### Play 单臂示例
```bash
python -m lerobot_play.record \
  --robot.type=airbot_play_follower \
  --robot.port=can0 \
  --robot.id=airbot_play \
  --robot.cameras='{
    hand_camera: {"type": "realsense", "serial_number_or_name": "336222071023", "width": 640, "height": 480, "fps": 30},
    env_cam_A:    {"type": "opencv",    "index_or_path": "/dev/video8",     "width": 640, "height": 480, "fps": 25}
  }' \
  --teleop.type=airbot_replay \
  --teleop.port=can1 \
  --teleop.id=airbot_replay \
  --display_data=false \
  --fps=30 \
  --dataset.repo_id=test_02 \
  --dataset.num_episodes=25 \
  --episode_time_sec=60 \
  --reset_time_sec=10 \
  --single_task="Grab the black cube" \
  --dataset.num_image_writer_threads_per_camera=4 \
  --dataset.num_image_writer_processes=0 \
  --dataset.video_encoding_batch_size=1
```

#### PTK 双臂示例
```bash
python -m lerobot_play.record \
  --robot.type=airbot_PTK_follower \
  --robot.left_arm_port=can0 \
  --robot.right_arm_port=can1 \
  --robot.id=PTK_follower \
  --robot.cameras='{
    left_hand_camera: {"type": "realsense", "serial_number_or_name": "243322073683", "width": 640, "height": 480, "fps": 30},
    right_hand_camera: {"type": "realsense", "serial_number_or_name": "243322072684", "width": 640, "height": 480, "fps": 30},
    env_camera: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30}
  }' \
  --teleop.type=airbot_PTK_leader \
  --teleop.left_arm_port=can2 \
  --teleop.right_arm_port=can3 \
  --teleop.id=PTK_leader \
  --display_data=false \
  --fps=30 \
  --dataset.repo_id=ptk_test \
  --dataset.num_episodes=25 \
  --episode_time_sec=60 \
  --reset_time_sec=10 \
  --single_task="Bimanual manipulation task" \
  --dataset.num_image_writer_threads_per_camera=4 \
  --dataset.num_image_writer_processes=0 \
  --dataset.video_encoding_batch_size=1
```

说明：
- 若提供 `--yaml`，命令行其他参数将被忽略，完全以 YAML 为准（不做合并）。
- `--robot.cameras` 为 JSON/YAML 字串，键名为用户自定义；值字段遵循 `lerobot` 相机配置定义（如 `opencv.index_or_path`、`realsense.serial_number_or_name` 等）。

### 2) YAML 配置

#### Play 单臂配置
```yaml
# configs/play.yaml
robot:
  type: airbot_play_follower
  port: can0
  id: airbot_play
  cameras:  # 可选
    hand_camera:
      type: realsense
      serial_number_or_name: "336222071023"
      width: 640
      height: 480
      fps: 30
      color_mode: RGB
      use_depth: false
      rotation: NO_ROTATION
    env_cam_A:
      type: opencv
      index_or_path: "/dev/video8"
      width: 640
      height: 480
      fps: 25
      rotation: NO_ROTATION
teleop:
  type: airbot_replay
  port: can1
  id: airbot_replay
run:
  fps: 30
  display_data: false
  num_episodes: 25
  episode_time_sec: 60
  reset_time_sec: 10
  single_task: "Grab the black cube"
dataset:
  repo_id: test_02  # 本地目录名
  video: true
  num_image_writer_processes: 0     # 可调，默认 0
  num_image_writer_threads_per_camera: 4  # 可调，默认 4
  video_encoding_batch_size: 1      # 可调，默认 1（即时编码）
  push_to_hub: false
```

#### PTK 双臂配置
```yaml
# configs/ptk.yaml
robot:
  type: airbot_PTK_follower
  left_arm_port: can0
  right_arm_port: can1
  id: PTK_follower
  cameras:  # 可选
    left_hand_camera:
      type: realsense
      serial_number_or_name: "243322073683"
      width: 640
      height: 480
      fps: 30
      color_mode: RGB
      use_depth: false
      rotation: NO_ROTATION
    right_hand_camera:
      type: realsense
      serial_number_or_name: "243322072684"
      width: 640
      height: 480
      fps: 30
      color_mode: RGB
      use_depth: false
      rotation: NO_ROTATION
    env_camera:
      type: opencv
      index_or_path: "/dev/video0"
      width: 640
      height: 480
      fps: 30
      rotation: NO_ROTATION
teleop:
  type: airbot_PTK_leader
  left_arm_port: can2
  right_arm_port: can3
  id: PTK_leader
run:
  fps: 30
  display_data: false
  num_episodes: 25
  episode_time_sec: 60
  reset_time_sec: 10
  single_task: "Bimanual manipulation task"
dataset:
  repo_id: ptk_test  # 本地目录名
  video: true
  num_image_writer_processes: 0
  num_image_writer_threads_per_camera: 4
  video_encoding_batch_size: 1
  push_to_hub: false
```

（根据你的决定：不暴露 `dataset.root` 配置项）

## 校验与错误处理

- 必填项：`robot.type/port/id`、`teleop.type/port/id`、`dataset.repo_id`、`run.num_episodes`、`run.episode_time_sec`。
- FPS 一致性：确保 `run.fps == dataset.fps`（内部创建 `LeRobotDataset.create(..., cfg.dataset.fps, ...)`，同时 `record_loop` 会校验）。
- 相机可选：若未配置任何相机，则判定为不允许“纯动作数据”录制 → 直接报警并退出。
- 连接与断开：finally 阶段关闭动作线程、断开 robot/teleop/相机。
- 单轮异常：记录日志（`log_say`），该轮不保存，继续下一轮。
- 不做 Robot/Teleop 自动重试。

## 数据集策略

- `LeRobotDataset.create(repo_id, fps=run.fps, robot_type=robot.name, features, use_videos=dataset.video, image_writer_processes, image_writer_threads=... * len(cameras), batch_encoding_size)`。
- `features` 由 `hw_to_dataset_features(robot.action_features, 'action', dataset.video)` 与 `hw_to_dataset_features(robot.observation_features, 'observation', dataset.video)` 合并。
- 每回合结束：`dataset.save_episode()`；不做 `push_to_hub`。

## 与现有脚本对齐

- 固定 gripper 第 7 维映射；
- `display_data=false` 时不初始化 rerun；
- 每轮结束回零；
- 单轮故障继续下一轮；
- 动作线程约 250Hz；录制 FPS 默认 30。

## 文件与目录

- `src/lerobot_play/record.py`：实现两种启动方式与主流程。
- `configs/play.yaml`：Play 单臂示例配置。
- `configs/ptk.yaml`：PTK 双臂示例配置。
- `docs/recording_design.md`：本设计文档。
- `scripts/record_play.sh`：Play 单臂常用参数封装。
- `scripts/record_ptk.sh`：PTK 双臂常用参数封装。

## 键盘快捷键

沿用 lerobot 默认键位；将在 README 中补充常见操作（开始/暂停/重录/停止）。

## 相机连接失败策略

任一配置的相机无法连接即报错退出（不进入录制），避免产生不完整数据。

## 数据命名与组织

沿用 lerobot 默认的数据集结构与 episode 命名规则（不做本地自定义扩展）。

## 扩展兼容性决策确认

基于新增的 PTK 双臂机器人类型，已确认以下扩展兼容性决策：

### 1) 动作转发线程适配 ✅
- **决策**：根据机器人类型自动适配动作转发逻辑
- **实现**：在动作转发线程中检测 `action` 类型（list vs list of lists）并相应处理
- **Play 单臂**：`action[6]` 处理第 7 维 gripper
- **PTK 双臂**：`action[0][6]` 和 `action[1][6]` 分别处理左右臂 gripper

### 2) 配置参数扩展 ✅
- **决策**：支持 `--robot.left_arm_port`/`--robot.right_arm_port` 格式
- **实现**：动态根据机器人类型判断来适配配置参数
- **Play 单臂**：使用 `--robot.port`
- **PTK 双臂**：使用 `--robot.left_arm_port` 和 `--robot.right_arm_port`

### 3) 重置策略修改 ✅
- **决策**：统一使用 `reset` 接口替换 `return_zero`
- **实现**：
  - 中间采集过程不需要 reset 和回零
  - PTK 结束时不是回到零点，而是执行自定义重置逻辑
  - 只有在数据采集完之后需要 reset
  - 所有机器人类型统一实现 `reset()` 方法

### 4) 相机配置策略 ✅
- **决策**：保持当前策略（完全可选，但若配置了任一相机连接失败则报错）

### 5) 数据集特征兼容 ✅
- **决策**：不需要特殊处理，通过 `hw_to_dataset_features` 自动处理

### 6) 工厂注册扩展 ✅
- **决策**：暂时保持当前 if-elif 结构，不需要重构

## 接口修改决策确认

### 1) Reset 接口设计 ✅
- **决策**：
  - `reset()` 方法不接受参数
  - 不区分"录制前重置"和"录制后重置"
  - 录制过程中无 reset 逻辑
  - PTK 重置是回到指定位置（由机器人内部实现）
- **实现**：无需修改现有机器人代码，使用现有的 `reset()` 方法

### 2) 录制流程调整 ✅
- **决策**：
  - 每轮录制结束后：不调用 reset
  - 重置阶段（`reset_time_sec`）：不调用 reset
  - 最终清理时：调用 `robot.reset()`
- **实现**：仅在录制完全结束时调用一次 `robot.reset()`

### 3) 错误处理策略 ✅
- **决策**：由于只在最后结束时调用 reset，不考虑中间失败问题
- **实现**：最终清理时调用 `robot.reset()`，失败则记录日志但不影响录制数据保存

## 实现要点

### 动作转发线程适配
- **Play 单臂**：`action` 为 `[7dim]` 列表，处理 `action[6]` gripper
- **PTK 双臂**：`action` 为 `[[left_7dim], [right_7dim]]` 嵌套列表，处理 `action[0][6]` 和 `action[1][6]` gripper

### 配置参数动态解析
- **Play 单臂**：`--robot.port` → `can_port`
- **PTK 双臂**：`--robot.left_arm_port` 和 `--robot.right_arm_port` → `left_arm_port` 和 `right_arm_port`

### 录制流程
1. 初始化：连接设备、启动动作转发线程
2. 录制循环：调用 `record_loop()` 进行数据采集
3. 重置阶段：调用 `record_loop()` 进行环境重置（不调用 robot.reset）
4. 保存数据：`dataset.save_episode()`
5. 最终清理：`robot.reset()` 并断开连接

---

我将按照以上确认的设计实现 `record.py` 的 PTK 支持，并创建对应的配置文件和脚本。
