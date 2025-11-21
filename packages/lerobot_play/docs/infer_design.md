# AIRBOT Play 推理子系统设计文档

---
title: AIRBOT Play 推理子系统设计文档
authors: airbot team
status: Draft
last_update: 2025-01-27
---

## 背景与目标

基于现有的4类具身模型推理测试文件，设计统一的 `lerobot_play.infer` 接口，支持以下模型：
- **ACT** (Action Chunking with Transformers)
- **DP** (Diffusion Policy)
- **PI0** (Policy Iteration 0)
- **SmolVLA** (Small Vision-Language-Action)

提供统一的命令行接口，支持同步和异步推理模式，并参考 `record.py` 的设计模式。

## 支持的模型类型

### 1) ACT 模型
- **同步推理**: `test_PTK_act_inference.py`
- **异步推理**: `test_PTK_act_async_infer.py`
- **特点**: 支持异步推理，使用 RobotClient 架构

### 2) Diffusion Policy 模型
- **同步推理**: `test_PTK_dp_inference.py`
- **特点**: 仅支持同步推理

### 3) PI0 模型
- **同步推理**: `test_PTK_pi0_inference.py`
- **特点**: 仅支持同步推理

### 4) SmolVLA 模型
- **同步推理**: `test_PTK_smolvla_inference.py`
- **异步推理**: `test_PTK_smolvla_async_infer.py`
- **特点**: 支持异步推理，使用 RobotClient 架构

## 架构设计

### 模块与职责

- `src/lerobot_play/infer.py`
  - 解析命令行参数
  - 根据 `--policy` 参数选择对应的推理模式
  - 构建机器人配置、相机配置
  - 初始化对应的策略模型
  - 执行同步或异步推理
  - 处理数据保存和清理

### 运行流程

```mermaid
flowchart TD
    A[启动: 解析 CLI 参数] --> B{参数验证}
    B -- 失败 --> Z[报错并退出]
    B -- 成功 --> C{选择推理模式}
    C -- 同步 --> D[构建机器人配置]
    C -- 异步 --> E[构建客户端配置]
    D --> F[初始化策略模型]
    E --> G[初始化 RobotClient]
    F --> H[执行同步推理]
    G --> I[执行异步推理]
    H --> J{保存数据?}
    I --> J
    J -- 是 --> K[保存推理结果]
    J -- 否 --> L[清理资源]
    K --> L
    L --> M[结束]
```

## 命令行接口设计

### 基本用法

```bash
python3 -m lerobot_play.infer --policy <policy_type> --task_description "<task>"
```

### 参数说明

#### 必需参数

- `--policy`: 策略类型，可选值：`act`, `dp`, `pi0`, `smolvla`
- `--task_description`: 任务描述，用于指定推理的任务目标

#### 可选参数

- `--save_data`: 是否保存推理结果，默认 `False`
- `--async_infer`: 是否使用异步推理，默认 `False`
  - 仅 `act` 和 `smolvla` 支持异步推理
- `--model_path`: 模型路径，**必需参数**，用户必须指定
- `--num_episodes`: 推理轮数，默认 1
- `--episode_time_sec`: 单次推理时长（秒），默认 100
- `--fps`: 推理帧率，默认 30
- `--device`: 计算设备，默认 `cuda`
- `--server_address`: 异步推理服务器地址，默认 `localhost:8080`
- `--save_path`: 数据保存路径，默认 `~/.cache/huggingface/lerobot/{policy_type}_infer_{date}`

#### 机器人配置参数（与 record.py 保持一致）

- `--robot.type`: 机器人类型，默认 `airbot_PTK_follower`
- `--robot.left_arm_port`: 左臂端口，默认 `can0`
- `--robot.right_arm_port`: 右臂端口，默认 `can1`
- `--robot.id`: 机器人ID，默认 `PTK_follower`
- `--robot.cameras`: 相机配置JSON字符串，格式与record.py相同

#### 相机配置参数（与 record.py 保持一致）

相机配置通过 `--robot.cameras` 参数以JSON格式提供，支持以下相机类型：

**RealSense相机**:
```json
{
  "left_hand_camera": {
    "type": "realsense",
    "serial_number_or_name": "243322073683",
    "width": 640,
    "height": 480,
    "fps": 30,
    "color_mode": "RGB",
    "use_depth": false,
    "rotation": "NO_ROTATION"
  }
}
```

**OpenCV相机**:
```json
{
  "env_camera": {
    "type": "opencv",
    "index_or_path": "/dev/video0",
    "width": 640,
    "height": 480,
    "fps": 30,
    "rotation": "NO_ROTATION"
  }
}
```

### 示例用法

```bash
# ACT 同步推理（完整配置）
python3 -m lerobot_play.infer \
  --policy act \
  --task_description "put the orange cube into the yellow bowl" \
  --model_path "/path/to/act/model" \
  --robot.type=airbot_PTK_follower \
  --robot.left_arm_port=can0 \
  --robot.right_arm_port=can1 \
  --robot.id=PTK_follower \
  --robot.cameras='{
    "left_hand_camera": {"type": "realsense", "serial_number_or_name": "243322073683", "width": 640, "height": 480, "fps": 30},
    "right_hand_camera": {"type": "realsense", "serial_number_or_name": "243322072684", "width": 640, "height": 480, "fps": 30},
    "env_camera": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30}
  }'

# ACT 异步推理
python3 -m lerobot_play.infer \
  --policy act \
  --task_description "put the orange cube into the yellow bowl" \
  --model_path "/path/to/act/model" \
  --async_infer \
  --server_address "localhost:8080"

# SmolVLA 异步推理并保存数据
python3 -m lerobot_play.infer \
  --policy smolvla \
  --task_description "pick up the red block" \
  --model_path "/path/to/smolvla/model" \
  --async_infer \
  --save_data \
  --num_episodes 3 \
  --save_path "/custom/save/path"

# 多轮推理
python3 -m lerobot_play.infer \
  --policy dp \
  --task_description "place the object" \
  --model_path "/path/to/dp/model" \
  --num_episodes 5 \
  --episode_time_sec 60

# 自定义服务器地址的异步推理
python3 -m lerobot_play.infer \
  --policy act \
  --task_description "manipulation task" \
  --model_path "/path/to/act/model" \
  --async_infer \
  --server_address "192.168.1.100:8080"
```

## 配置管理

### 机器人配置

**不提供默认配置**，所有配置通过命令行参数指定，与 `record.py` 保持完全一致：

- 机器人类型：`--robot.type`
- 端口配置：`--robot.left_arm_port`, `--robot.right_arm_port`
- 机器人ID：`--robot.id`
- 相机配置：`--robot.cameras` (JSON格式)

### 模型配置

**不提供默认模型路径**，用户必须通过 `--model_path` 参数指定：

```bash
# 用户必须指定模型路径
--model_path "/path/to/your/model"
```

**模型路径验证**：
- 检查指定路径是否存在
- 验证路径是否为有效的模型目录
- 提供清晰的错误信息

### 相机配置

相机配置通过 `--robot.cameras` 参数以JSON格式提供，支持与 `record.py` 相同的相机类型和配置选项。

**相机配置灵活性**：
- 支持部分相机配置，未配置的相机自动跳过
- 支持与 record.py 相同的相机类型和配置选项

### 数据保存配置

**默认保存路径**：`~/.cache/huggingface/lerobot/{policy_type}_infer_{date}`

**路径规则**：
- `{policy_type}`: 策略类型 (act, dp, pi0, smolvla)
- `{date}`: 当前日期，格式为 YYYY-MM-DD
- 示例：`~/.cache/huggingface/lerobot/act_infer_2025-01-27`

**自定义保存路径**：通过 `--save_path` 参数指定

### 异步推理配置

**服务器配置**：
- `--server_address`: 服务器地址，默认 `localhost:8080`
- `policy_type`: 与 `--policy` 参数一致
- `pretrained_name_or_path`: 与 `--model_path` 参数一致
- 其他参数采用默认设置

## 实现细节

### 同步推理流程

1. **初始化阶段**
   - 验证模型路径有效性
   - 构建机器人配置（与 record.py 一致）
   - 初始化机器人连接
   - 加载策略模型
   - 创建数据集配置

2. **推理阶段**
   - 执行 `record_loop` 进行推理
   - 处理键盘事件
   - 记录详细日志信息
   - 可视化（默认关闭）

3. **多轮推理管理**
   - 每轮结束后机器人归零
   - 确保每轮推理的独立性
   - 记录每轮推理的详细信息

4. **清理阶段**
   - 断开机器人连接
   - 清理相机资源
   - 保存数据（如果指定）
   - 记录性能统计信息

### 异步推理流程

1. **初始化阶段**
   - 验证模型路径有效性
   - 构建机器人配置（与 record.py 一致）
   - 创建 RobotClient 配置
   - 初始化 RobotClient

2. **推理阶段**
   - 启动动作接收线程
   - 执行控制循环
   - 处理中断信号
   - 记录详细日志信息

3. **多轮推理管理**
   - 每轮结束后机器人归零
   - 确保每轮推理的独立性
   - 记录每轮推理的详细信息

4. **清理阶段**
   - 停止客户端
   - 等待线程结束
   - 可视化队列大小（可选）
   - 记录性能统计信息

## 异常处理

### 参数验证
- 检查必需参数是否提供（`--policy`, `--task_description`, `--model_path`）
- 验证策略类型是否支持（act, dp, pi0, smolvla）
- 检查异步推理支持性（仅 act 和 smolvla 支持）
- 验证模型路径有效性（检查文件是否存在）

### 运行时异常
- 机器人连接失败：立即退出，不保存任何数据
- 模型加载失败：提供详细错误信息，指导用户修正路径
- 相机连接失败：可选，记录警告，继续执行
- 推理过程中断：立即退出，不保存任何数据

### 资源清理
- 确保机器人安全归零（每轮结束后）
- 断开所有连接
- 清理线程资源
- 记录性能统计信息

## 返回值设计

### 成功返回
```python
{
    "status": "success",
    "policy": "act",
    "task": "put the orange cube into the yellow bowl",
    "episodes_completed": 1,
    "data_saved": False,
    "execution_time": 120.5,
    "save_path": "~/.cache/huggingface/lerobot/act_infer_2025-01-27",
    "performance_stats": {
        "total_time": 120.5,
        "avg_episode_time": 120.5,
        "model_load_time": 15.2
    }
}
```

### 错误返回
```python
{
    "status": "error",
    "error_type": "model_loading_failed",
    "error_message": "无法加载模型文件: /path/to/model",
    "suggestion": "请检查模型路径是否正确",
    "policy": "act",
    "model_path": "/path/to/model"
}
```

### 日志输出
- 记录推理开始、结束时间
- 记录每轮推理的详细信息
- 记录错误和异常信息
- 提供性能统计信息

## 设计决策总结

基于您的最终决策，以下是所有设计要点的总结：

### 1. 配置管理策略
**决策**: 使用统一的配置文件，通过策略类型区分
- 与 record.py 保持完全一致的参数接口
- 支持机器人配置和相机配置的 JSON 格式

### 2. 模型路径管理
**决策**: 用户自定义，不提供默认配置，通过 `--model_path` 参数指定
- 验证模型路径有效性，检查文件是否存在
- 提供清晰的错误信息，指导用户修正路径

### 3. 异步推理架构
**决策**: 集成到主进程中，使用线程和 RobotClient 架构
- 配置参数与同步推理保持一致
- 新增 `--server_address` 参数，默认 `localhost:8080`

### 4. 数据保存策略
**决策**: 使用 LeRobotDataset 格式，保持与训练数据一致性
- 默认保存路径：`~/.cache/huggingface/lerobot/{policy_type}_infer_{date}`
- 支持自定义保存路径

### 5. 错误恢复机制
**决策**: 立即退出，不保存任何数据
- 机器人连接失败：立即退出
- 模型加载失败：提供详细错误信息
- 推理过程中断：立即退出

### 6. 可视化支持
**决策**: 默认关闭，通过参数启用
- 默认关闭可视化以提高性能
- 支持通过参数启用可视化

### 7. 多轮推理支持
**决策**: 支持多轮推理，每轮独立
- 每轮结束后机器人归零
- 确保每轮推理的独立性
- 支持 `--num_episodes` 参数

### 8. 性能监控
**决策**: 提供基本的执行时间统计
- 记录推理开始、结束时间
- 记录每轮推理的详细信息
- 提供性能统计信息

## 详细设计要点

基于您的最终决策，以下是详细的设计要点：

### 9. 异步推理的服务器配置
**设计决策**: 异步推理使用 RobotClient 架构，配置参数与同步推理保持一致
- **policy_type**: 与同步推理的 `--policy` 参数一致
- **pretrained_name_or_path**: 与同步推理的 `--model_path` 参数一致
- **server_address**: 新增参数，默认 `localhost:8080`
- **其他参数**: 采用默认设置（chunk_size_threshold=0.5, actions_per_chunk等）

### 10. 模型路径验证
**设计决策**: 验证模型路径有效性，检查文件是否存在
- 检查 `--model_path` 指定的路径是否存在
- 验证路径是否为有效的模型目录
- 提供清晰的错误信息，指导用户修正路径

### 11. 相机配置
**设计决策**: 相机配置与 record.py 完全一致
- 支持与 record.py 相同的相机类型和配置选项
- 支持部分相机配置，未配置的相机自动跳过
- 使用相同的 JSON 格式配置

### 12. 数据保存位置
**设计决策**: 自动创建目录，使用默认路径
- **默认路径**: `~/.cache/huggingface/lerobot/{policy_type}_infer_{date}`
- **自动创建**: 如果目录不存在，自动创建
- **日期格式**: 使用 `YYYY-MM-DD` 格式
- **示例**: `~/.cache/huggingface/lerobot/act_infer_2025-01-27`

### 13. 多轮推理状态管理
**设计决策**: 每轮结束后机器人归零
- 每轮推理结束后，调用 `robot.return_zero()` 或 `robot.reset()`
- 确保每轮推理的独立性
- 避免状态累积影响后续推理

### 14. 错误日志和调试信息
**设计决策**: 提供详细的推理过程日志
- 记录推理开始、结束时间
- 记录每轮推理的详细信息
- 记录错误和异常信息
- 提供性能统计信息

### 15. 与现有脚本的兼容性
**设计决策**: 复用现有脚本的核心逻辑
- 复用现有测试脚本中的机器人配置逻辑
- 复用相机配置和连接逻辑
- 复用模型加载和推理逻辑
- 保持与现有代码的一致性

## 实现优先级

### Phase 1: 核心功能
1. 实现基本的命令行参数解析
2. 实现同步推理流程
3. 实现基本的异常处理

### Phase 2: 异步支持
1. 实现异步推理流程
2. 实现 RobotClient 集成
3. 实现线程管理

### Phase 3: 高级功能
1. 实现配置管理
2. 实现数据保存
3. 实现性能监控

### Phase 4: 优化和测试
1. 性能优化
2. 错误处理完善
3. 单元测试和集成测试

## 总结

本设计文档提供了 `lerobot_play.infer` 模块的完整设计方案，基于您的决策：

### 已确定的决策
1. **配置管理**: 统一配置文件，通过策略类型区分
2. **模型路径**: 用户自定义，不提供默认配置，通过 `--model_path` 参数指定
3. **异步推理**: 集成到主进程中，使用线程和 RobotClient 架构
4. **数据保存**: 使用 LeRobotDataset 格式，保持与训练数据一致性
5. **错误处理**: 立即退出，不保存任何数据
6. **可视化**: 默认关闭，通过参数启用
7. **多轮推理**: 支持多轮推理，每轮独立
8. **性能监控**: 提供基本的执行时间统计

### 核心特性
- **统一的命令行接口**，支持4种策略类型 (ACT, DP, PI0, SmolVLA)
- **与 record.py 完全一致的参数接口**，包括机器人配置和相机配置
- **同步和异步推理支持**，满足不同性能需求
- **用户自定义配置**，不提供默认配置，提高灵活性
- **完善的异常处理**，确保系统稳定性
- **清晰的实现路径**，分阶段实现功能

### 核心特性
- **统一的命令行接口**，支持4种策略类型 (ACT, DP, PI0, SmolVLA)
- **与 record.py 完全一致的参数接口**，包括机器人配置和相机配置
- **同步和异步推理支持**，满足不同性能需求
- **用户自定义配置**，不提供默认配置，提高灵活性
- **完善的异常处理**，确保系统稳定性
- **清晰的实现路径**，分阶段实现功能

### 已确定的设计要点
1. **异步推理服务器配置**: 使用 RobotClient 架构，配置参数与同步推理保持一致
2. **模型路径验证**: 验证模型路径有效性，检查文件是否存在
3. **相机配置灵活性**: 支持部分相机配置，未配置的相机自动跳过
4. **数据保存位置**: 默认路径 `~/.cache/huggingface/lerobot/{policy_type}_infer_{date}`
5. **多轮推理状态管理**: 每轮结束后机器人归零，确保独立性
6. **错误日志和调试信息**: 提供详细的推理过程日志
7. **与现有脚本的兼容性**: 复用现有脚本的核心逻辑

通过这个设计，用户可以通过简单的命令行调用不同的具身模型进行推理，同时保持与现有 `record.py` 模块的完全一致性。
