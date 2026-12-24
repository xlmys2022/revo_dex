# RevoDex · Free Locomotion

在 MuJoCo 中用 PPO 训练 BrainCo Revo 2 触觉版右手。手掌自然趴在桌面上，策略只控制六个手指驱动器，目标是沿世界坐标 +X 持续移动。接触、滑动、爬行、翻滚和恢复都可以由策略自行探索。基座自由浮动，没有外部推进或预设步态。仅用于仿真。

## 运行

在项目根目录执行。已有模型可直接评估。

```bash
conda activate revo_dex
python eval.py                         # 5 个回合，每回合 10 秒
python eval.py --render --episodes 1   # 实时回放，按 Esc 退出
python eval.py --record --episodes 1   # 录制一个完整回合
python eval.py --seconds 30            # 检查较长时间内能否持续移动
python train.py --resume               # 再训练 204800 步
python train.py                        # 从零开始，覆盖模型和训练日志
```

训练和数值评估不需要图形桌面。实时回放使用 GLFW。单独录制默认使用 EGL，保存第一回合至 `results/locomotion.mp4`。每次重新训练或续训后，可再次运行录制命令更新视频。

在新的 Linux 机器上安装 CPU 环境时运行以下命令。项目包含模型网格。

```bash
conda create -n revo_dex python=3.11 pip -y
conda activate revo_dex
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
python -m pip install -r requirements.txt
```

## 任务

- `assets/hand.xml` 将手掌朝下、手指朝 +X 放置。初始电机角度见 `config.yaml`，拇指内收外展为 10°，其余通道为 5°。每次重置后先在重力下静置 2 秒，再记录整手质心起点。
- 控制频率 50 Hz，仿真步长 2 ms。默认每回合 500 个控制步，仅到时截断。物理数值异常会报错。手掌可持续接触地面，任何空间朝向都可继续运动。
- 单步奖励为 `1000 × (x_next − x_now)`，其中 x 是整手质心在世界 +X 轴上的坐标，单位为米。每前进 1 mm 得 1 分，后退等量扣分。奖励不裁剪、不归一化。未折扣累计奖励等于全程净位移的毫米数。
- 42 维观测由 6 个按关节范围归一化的主动角度、6 个角速度、6 个目标位置误差、6 个上一步动作、掌部局部线速度与角速度各 3 维、局部重力与目标方向各 3 维以及 6 路法向力组成。受力来自五指远端和触觉模块各自对地接触的合力，以及手掌对地接触力。

## 训练与读数

`train.py` 使用 Stable-Baselines3 PPO、4 个 CPU 环境、两层 64 单元的 Tanh 网络和 0.999 折扣因子。`--timesteps` 指定本次新增步数，按完整的 2048 步采样批次向上取整。续训时从 `models/ppo_hand.zip` 和 `models/vecnormalize.pkl` 恢复策略、优化器和观测归一化统计量。评估期间冻结统计量。

训练终端及 `results/training.csv` 每 10240 步及结束时记录最近最多 50 个完整回合的统计。续训追加记录，重新开始回合统计窗口。`results/training_curve.png` 展示两条位移曲线。

| 字段 | 含义 |
|---|---|
| Steps | 各环境累计控制步数 |
| Forward | 整个回合沿 +X 的平均净位移，单位 cm |
| Late-DX | 从回合中点至结束的平均净位移，单位 cm |
| Elapsed | 累计训练耗时，CSV 单位为秒 |

`eval.py` 从种子 1000 开始，每个回合给初始电机目标加入 ±0.005 rad 的小扰动，然后使用确定性策略。每行对应一次评估，步数和耗时按该回合统计。默认 10 秒测试中，若 Forward 至少 5 cm 且 Late-DX 至少 1.5 cm，计为一次达标。目标是 5 次中至少 4 次达标。延长到 30 秒后，Late-DX 对应最后 15 秒，可用来辨别运动是否持续。

## 机械模型

模型来自 [BrainCo 官方 Revo 2 右手 URDF](https://github.com/BrainCoTech/brainco-description/blob/da568324b86b74538dd1e08479103faa90dd9647/revo2_system/urdf/revo2_right.urdf)，由同版本的 `urdf_to_mjcf.py` 以 URDF 惯量模式转换。保留原始网格、质量（390 g）、惯量、关节轴、限位和五个触觉模块。分发前请核对上游许可。

- 六维动作顺序为拇指屈伸、拇指内收外展、食指、中指、无名指、小指。位置目标按主动关节与耦合关节中更严格的速度上限逐物理步插值。拇指远端与近端屈伸比为 1，其余四指为 1.155。
- 执行器力矩上限依次为 1.1、0.5、2、2、2、2 N·m。位置伺服使用 kp=6、kv=0.09、主动关节等效转子惯量 0.00025 kg·m²。伺服参数未经真机标定。速度约束作用于电机目标，不直接改写碰撞产生的关节速度。
