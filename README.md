# RevoDex · Revo 2 灵巧手平地行走

在原生 MuJoCo 中，用 Stable-Baselines3 的 PPO 控制独立的 Revo 2 触觉版右手。目标是在水平地面上持续向世界坐标 +X 方向前进。基座自由浮动，六个手指驱动器是唯一的控制通道。没有外部推进、步态时钟和指定的落指顺序。仅用于仿真。

**当前基线未通过持续行走测试。** 随附策略使用下述三项奖励，训练 204800 步后原参数续训 204800 步，合计约 4 分 05 秒。种子 1000–1004 的 5 次评估均在 2.52–2.68 秒时翻倒，平均前移 7.95 cm，包含向前倾倒的位移。首回合的拇指在后段失去支撑，负载集中到中指和无名指。可查看[完整首回合录像](results/locomotion.mp4)和[训练曲线](results/training_curve.png)。

## 运行

已有环境时在项目根目录运行。首次查看已保存策略可以直接使用 `eval.py`。

```bash
conda activate revo_dex
python eval.py                         # 5 次确定性评估
python eval.py --render --episodes 1   # MuJoCo 实时查看
python eval.py --record --episodes 1   # 录制到 results/locomotion.mp4
python train.py --resume               # 在已有模型上再训练 204800 步
python train.py                        # 从零训练，覆盖同名模型和训练日志
```

在其他 Linux 机器上安装 CPU 版环境时使用以下命令。模型网格已经随项目放好，无需再次转换。

```bash
conda create -n revo_dex python=3.11 pip -y
conda activate revo_dex
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
python -m pip install -r requirements.txt
```

训练和数值评估无需图形界面。实时查看需要可用的图形桌面。单独录制时默认使用 EGL，按仿真时间输出第一回合的 960×540 视频，翻倒时停止。可通过环境变量 `MUJOCO_GL` 选择本机已有的渲染后端。

## 训练与评估

- `config.yaml` 设置初始姿态、奖励尺度和训练参数。物理步长 2 ms，每 10 步更新一次策略，回合上限 10 秒。
- PPO 使用 4 个 CPU 环境、每个环境 512 步、两层 64 单元的 Tanh 网络。可加 `--timesteps 10240` 指定本次新增步数，SB3 向上取整到完整的 2048 步采样批次。初始动作标准差约 0.25，限制初始探索撞击。
- `models/ppo_hand.zip` 保存策略和优化器，`models/vecnormalize.pkl` 保存匹配的观测归一化统计。两者需要成对使用。续训会恢复模型参数并追加 CSV，环境从新回合开始。评估冻结统计量。
- 终端和 `results/training.csv` 每 10240 步及结束时报告累计步数、最近 50 个已结束回合的平均原始回报、平均质心净位移（cm）、翻倒回合比例、按控制步加权的手掌触地比例和累计训练耗时。续训重新统计最近回合。训练结束后生成 `results/training_curve.png`。
- 评估种子从 1000 开始，初始电机目标随机扰动 ±0.005 rad 并稳定 0.2 秒。只计算策略接管后的净位移。相对初始姿态倾斜超过 60° 或手掌连续触地 0.5 秒即终止。通过单次测试需完成 10 秒、前进至少 5 cm、后半程前进超过 0.5 cm、手掌触地比例不超过 10%。首版目标是 5 次中至少通过 4 次，并结合录像确认有手指支撑和重新着地。提前终止的位移也会如实显示。

## 模型和控制

[官方模型](https://github.com/BrainCoTech/brainco-description/tree/da568324b86b74538dd1e08479103faa90dd9647/revo2_system) 来自 BrainCo 的 `20261025` 版本。使用该版本的 `urdf_to_mjcf.py` 以 URDF 惯量模式转换 `revo2_system/urdf/revo2_right.urdf`。保留质量（总计 390 g）、惯量、关节轴、视觉与碰撞网格以及五个触觉模块。相同网格共用文件。模型权益归原作者，分发前请核对上游许可。

- `assets/hand.xml` 增加自由基座、五组 MuJoCo 关节等式和六个受限位置伺服。拇指远端屈伸与近端之比为 1，其余四指为 1.155。仿真伺服采用 kp=6、kv=0.09、主动关节等效转子惯量 0.00025 kg·m²，这些参数未经真机标定。
- 六维动作依次为拇指屈伸、拇指内收外展、食指、中指、无名指、小指。位置目标按 URDF 角度范围裁剪，按主从关节中更严格的速度上限逐物理步插值。力矩上限依次为 1.1、0.5、2、2、2、2 N·m。速度限制作用于目标轨迹，接触冲击下不直接裁剪物理状态。
- `assets/scene.xml` 定义水平面、重力、光照和接触参数。`env.py` 在重力下稳定 2 秒并记录初始支撑姿态。训练从该姿态开始。40 维观测由关节相对角、角速度、目标误差、上一步动作各 6 维，掌部线速度、角速度、重力方向各 3 维，前进方向 2 维和五指受力 5 维组成。触觉近似使用每指远端及触觉模块对地的法向力之和，忽略指间自碰撞。

## 三项奖励

1. 用整手质心前向速度除以 0.02 m/s，裁剪至 [-1, 1]。手掌触地时不给正向收益。为了减少前倾翻倒形成的虚假进展，正向收益乘以 `exp((cos(倾角) - 1) / (1 - cos(12°)))`，倾角以初始支撑姿态为零点。
2. 在跟随手掌的初始姿态参考系中，计算五个指尖相对各自参考点的偏移，按米计。扣除 `150 × Σ(0.25 Δx² + Δy² + Δz²)`。当五指都横向偏移 1 cm 时，惩罚为 0.075。同样幅度的前后偏移只扣 0.01875。该项只计分，不施加物理力。
3. 手掌与地面法向力超过 0.05 N 时扣 1 分。奖励不做在线归一化。

前向速度参考 [Gymnasium Ant](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/mujoco/ant_v5.py)，观测参考 [ANYmal](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/anymal.py)。位置增量和指尖偏移参考 [Fingers as Legs 第 IV 节及消融实验](https://arxiv.org/html/2609.17172v1#S4)，奖励尺度和倾斜处理根据 Revo 2 调整。训练与归一化参考 [RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)。
