<!--
 * @Copyright: qiuzhi.tech
 * @Author: hanyang
 * @Date: 2025-09-10 14:56:14
 * @LastEditTime: 2025-09-28 11:18:50
-->
# lerobot_play_async_infer 项目简介

基于 lerobot_play框架支持的pi0.5官方模型异步推理
- 添加滤波平滑推理airbot_play_follower_LPS

## 硬件连接



## 运行环境快速概览

建议：
Python 3.12
OS: Linux (推荐 Ubuntu 24.04)



## 仓库目录结构
```bash
.
├── CHANGELOG.md
├── docs
│   └── data_collect_format.md
├── examples
├── LICENSE
├── pyproject.toml
├── README.md
├── requirements.txt
├── scripts
│   └── record.sh
├── setup.py
├── src
│   └── lerobot_play
│       ├── robots
│       │   ├── airbot_play_follower   # airbot_play + G2 EEF 机械臂
│       │   │   ├── airbot_play_follower.py
│       │   │   ├── airbot_play_follower_LPS.py
│       │   │   ├── config_play_follower.py
│       │   │   ├── config_play_follower_LPS.py
│       │   │   ├── __init__.py
│       │   └── __init__.py
│       └── teleoperators
│           ├── airbot_play_leader_e2   # 带E2的airbot_play 机械臂
│           ├── airbot_replay           # replay
│           └── __init__.py
└── tests
    ├── test_1f1.py
    ├── test_play_control.py
    ├── test_rs_camera.py
    └── test_usb_camera.py

```

## 快速安装

```bash
conda create -n lerobot_async python=3.12
conda activate lerobot_async
cd thridparty/openpi
pip install -e . -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
pip install grpcio -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
pip install airbot_hardware_py-5.2.6-cp312-cp312-manylinux_2_39_x86_64.whl
cd ../..
pip install -e . -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

## 启动方式

#### 异步推理 (Asynchronous Inference)

异步推理采用客户端-服务器架构，将模型推理与机器人控制分离，提供更高的性能和稳定性。

##### 异步推理原理

异步推理系统由两个独立进程组成：

1. **推理服务器**：专门负责模型推理计算
   - 预加载模型到GPU内存
   - 持续监听推理请求
   - 批量处理推理任务
   - 返回推理结果

2. **机器人客户端**：负责机器人控制和数据采集
   - 发送观测数据到推理服务器
   - 接收推理结果
   - 执行机器人动作
   - 处理相机数据

##### 异步推理优势

- **性能提升**：
  - 模型预加载，减少推理延迟
  - 批量处理，提高GPU利用率
  - 避免模型重复加载开销

- **稳定性增强**：
  - 推理错误不影响机器人控制
  - 服务器崩溃可独立重启
  - 支持多机器人共享推理服务

- **资源优化**：
  - GPU资源集中管理
  - 支持多客户端并发
  - 降低单机资源消耗

##### 异步推理脚本

1. **ACT 异步推理**
```bash
bash scripts/asncy_infer.sh
```

##### 异步推理参数说明

| 参数 | 含义 | 推荐值 | 说明 |
|------|------|--------|------|
| `--async_infer` | 启用异步推理 | `true` | 必需参数，启用异步推理模式 |
| `--server_address` | 服务器地址 | `localhost:8080` | 必需参数，异步推理服务器地址 |
| `--policy` | 策略类型 | `openpi_pi05`, `openpi_pi0` | 必需参数, 支持openpi官方仓库训练的pi0.5,pi0 |
| `--task_description` | 任务描述 | 字符串 | 必需参数，描述推理任务目标 |
| `--model_path` | 模型路径 | 绝对路径 | 必需参数，指定训练好的模型目录 |
| `--config_path` | 配置路径 | 绝对路径 | 必需参数，指定训练模型的配置路径，包含config.py |
| `--save_data` | 保存数据 | `true`/`false` | 可选，是否保存推理结果 |
| `--num_episodes` | 推理轮数 | `1` | 可选，执行推理的轮数 |
| `--episode_time_sec` | 单次时长 | `100` | 可选，每轮推理的时长（秒） |
| `--fps` | 推理帧率 | `30` | 可选，推理时的帧率 |
| `--chunk_size_threshold` | 动作队列剩余动作阈值 | `0.5` | 可选，控制发送新的observation的时机 |
| `--device` | 计算设备 | `cuda` | 可选，指定计算设备 |
| `--save_path` | 保存路径 | 自动生成 | 可选，自定义数据保存路径 |
| `--robot.type` | 机器人类型 | `airbot_PTK_follower` | 可选，支持 `airbot_play_follower` 和 `airbot_PTK_follower`，可尝试`airbot_PTK_follower_LPS`（添加平滑滤波，但会影响成功率） |
| `--robot.port` | 机器人端口 | `can0` | 可选，Play 单臂机器人端口 |
| `--robot.left_arm_port` | 左臂端口 | `can0` | 可选，PTK 双臂机器人左臂端口 |
| `--robot.right_arm_port` | 右臂端口 | `can1` | 可选，PTK 双臂机器人右臂端口 |
| `--robot.id` | 机器人ID | `PTK_follower` | 可选，机器人标识符 |
| `--robot.cameras` | 相机配置 | JSON字符串 | 必须，相机配置信息 |
| `--camera_names` | 相机名 | `"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"` | 必须， 与openpi的训练config中保持一致，与robot.cameras保持一致 |

##### 异步推理示例

```bash
python3 -m lerobot_play.infer \
    --policy openpi_pi05 \
    --task_description "pick the blocks" \
    --model_path "/home/cytham/workspace/gitlab/openpi/checkpoints/fold_t/17000/"\
    --config_path "/home/cytham/workspace/gitlab/openpi/data/fold_clothes_pi05/"\
    --async_infer \
    --server_address "localhost:8080" \
    --robot.type=airbot_PTK_follower_LPS \
    --robot.left_arm_port=can_left \
    --robot.right_arm_port=can_right \
    --robot.id=PTK_follower \
    --robot.cameras='{
        "left_wrist_0_rgb": {"type": "opencv", "index_or_path": "/dev/video4", "width": 640, "height": 480, "fps": 25},
        "right_wrist_0_rgb": {"type": "opencv","index_or_path": "/dev/video6", "width": 640, "height": 480, "fps": 25},
        "base_0_rgb": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 25}
    }' \
    --num_episodes=1 \
    --episode_time_sec=100 \
    --fps=30
```

##### 异步推理部署

1. **启动推理服务器**：
```bash
# 在服务器机器上启动推理服务
python -m lerobot.scripts.server.policy_server \
    --host="localhost" \
    --port=8080
```

2. **启动机器人客户端**：
```bash
# 在机器人控制机器上启动客户端
python3 -m lerobot_play.infer \
    --policy openpi_pi05 \
    --async_infer \
    --server_address "server_ip:8080"
```
