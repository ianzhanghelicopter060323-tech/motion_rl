# G1 与 Go2 平地步态及 PD 增益联合训练

## AutoDL RTX 4090 上训练 G1 联合运动策略

在服务器上已经同步到本版本的仓库根目录运行。默认开启固定指令缩放和速度自适应相位，采用影子早停。正常结束或确认性能早停后，训练环境退出，随后在独立 Isaac Sim 进程筛选全部有效 checkpoint，再对前五名做完整评估。

```bash
run="$HOME/autodl-tmp/motion_ws/runs/g1_joint_motion/seed42_$(date +%Y%m%d-%H%M%S)"
bash lets_go.sh -- bash script/g1_gain.sh train --joint-motion \
  --seed 42 --num_envs 2048 --max_iterations 3000 --output_dir "$run"
```

提交长跑前可用独立输出目录验证两次指令切换与策略输入。`--max_iterations` 始终表示累计 PPO 更新数。

```bash
bash lets_go.sh -- bash script/g1_gain.sh train --joint-motion --preflight \
  --seed 42 --num_envs 64 --output_dir "${run}_preflight"

bash lets_go.sh -- bash script/g1_gain.sh train --resume "$run/latest.pt" \
  --max_iterations 3000 --output_dir "${run}_resume_$(date +%Y%m%d-%H%M%S)"

bash lets_go.sh -- bash script/evaluate_g1_motion.sh --run-dir "$run"
```

每 50 次更新保存里程碑，补存最后有效模型。`model_49.pt` 对应完成 50 次更新。另保留首轮及 `latest.pt`、按训练回报和稳定跟踪分别选出的备份。监控记录在 `motion_metrics.jsonl` 和 `reviews.jsonl`，最终结果在 `evaluation/ranking.json`、`evaluation/scenarios.csv` 及同目录下的原始轨迹。折返速度和启停按 20 秒脚本指令测试。原地左右转为 ±0.6 rad/s，左右弧线为 1.0 m/s 与 ±0.5 rad/s。排名按最差场景完成率、各场景等权的误差名次、原始轮次依次比较。

另开同种子对照时，可单独指定 `--command-normalization dynamic` 或 `--phase-period fixed`。固定周期为 0.8 秒；自适应原地转向周期由 `--turn-period 1.2 0.8` 控制。默认落脚前移权重为 0，若开启，原地转向关闭该项，弧线行走按偏航幅度降低权重。`--early-stop enforce` 仅在独立复核确认后提前停止。阈值可通过 `--monitor-config` 的 JSON 覆盖，最终生效值写入 `run.json`。首轮建议保留默认影子模式。

```bash
bash lets_go.sh -- bash script/g1_gain.sh backtest --run-dir "$run"
```

## AutoDL RTX 5090 上训练 G1 实验 10

从随机初始化开始，沿用实验 09 的混合指令、相位观测、PPO 和自动评估。三项奖励控制过快落脚、相邻异侧落脚的前向步长和单支撑摆踝相对高度。步频目标独立于相位时钟。使用种子 42、2,048 个环境、最多 1,000 次累计 PPO 更新，启用独立复核确认后的早停。

```bash
run="$HOME/autodl-tmp/motion_ws/runs/10-g1-gait-refinement/seed42_$(date +%Y%m%d-%H%M%S)"
bash lets_go.sh -- bash script/g1_gain.sh train --joint-motion --gait-refinement \
  --early-stop enforce --num_envs 2048 --seed 42 --max_iterations 1000 --output_dir "$run"
```

首次配置使用 0.10 的频率惩罚权重、0.04 的步长奖励权重、8 cm 的步长标准差和 15% 的落脚间隔容差。符合 60 ms 最短腾空和 40 ms 连续接触条件的单脚落地才纳入检测。过早的异侧落脚计频率惩罚，结束本段落脚间隔，并跳过步长加分。单步事件除以控制步长，抵消 Isaac Lab 的奖励时间缩放。弧线随偏航幅度放宽间隔、降低步长权重。完整默认参数可用 `--gait-refinement-config` 指定 JSON 覆盖，有效配置保存在 `run.json`。每次 PPO 更新的奖励分项、指令分类采样数和有效落脚数写入 `motion_metrics.jsonl`。

续训从 `latest.pt` 及同级 `params/` 恢复，输出到新目录。独立评估可重跑完整筛选，也可回放单个模型。

```bash
bash lets_go.sh -- bash script/g1_gain.sh train --resume "$run/latest.pt" \
  --early-stop enforce --max_iterations 1000 --output_dir "${run}_resume_$(date +%Y%m%d-%H%M%S)"
bash lets_go.sh -- bash script/evaluate_g1_motion.sh --run-dir "$run"
bash lets_go.sh -- bash script/evaluate_g1_motion.sh --checkpoint "$run/latest.pt" \
  --output_dir "${run}_latest_replay"
```

`evaluation/ranking.json` 保留原排名，同时列出实验 09 的归档对照和实验 10 最佳、末次模型的同场景结果。原始轨迹包含左右踝的世界坐标、接触状态和机身高度，场景结果包含落脚交替比例。

## AutoDL RTX 4090 上续训 G1

在仓库根目录执行 `bash script/train_g1_from200.sh`。脚本自动激活
`/root/autodl-tmp/motion_ws/env`，使用无头 NVIDIA Vulkan ICD，并从
`/root/autodl-tmp/motion_ws/checkpoints/g1/lower-gain-first-3000/model_200.pt`
恢复下肢增益训练。保留 checkpoint 同级的 `params/`。默认使用 2048 个环境，
训练到累计 3000 次 PPO 更新，每次在 `motion_ws/runs/g1_gain/` 下建立独立目录。

使用 `MOTION_RL_G1_CHECKPOINT` 指向另一份兼容模型，也可传入
`--num_envs`、`--max_iterations` 或 `--output_dir`。执行 `bash lets_go.sh` 可进入
交互训练 Shell，执行 `bash lets_go.sh -- <命令>` 可在同一环境运行单条命令。
4090 使用 `motion_ws/cache/isaac-assets/g1_minimal.usd` 中的本地资产，
也可通过 `MOTION_RL_G1_USD` 指定兼容的 G1 USD。

### G1 下肢增益与交替支撑

默认下肢联合训练和旧版 200r 模型续训采用每步 Kp/Kd 限幅 1.0/0.1、零熵系数、累计 3000 次 PPO 更新。第 200 轮模型从编号 201 继续到 2999。每次运行记录生效的限幅和交替权重。恢复新版模型时沿用已保存的交替权重，显式参数可覆盖它。固定 PD 和 `--gain-scope` 三组匹配对照默认沿用原奖励。

```bash
bash script/train_g1_from200.sh                            # 交替组
bash script/train_g1_from200.sh --alternation-weight 0     # 原奖励对照
```

`src/g1_gain/rewards.py` 用两个踝部接触传感器判定单支撑。平面指令速度大于 0.1 m/s、连续单支撑满 80 ms 才确认该侧。允许经过双支撑换脚，腾空、停止指令和回合重置会清除上一侧记录。有效换脚仅奖励一次，默认每次最多 0.02，按上一段单支撑时长除以 0.25 s 的比例缩放并封顶。该权重为初始实验值。支撑历史仅用于奖励和统计。

**先判断是否走得好、走得稳。** 按预先设定的 `--max-rmse` 阈值评估 0.5 和 1.0 m/s，两档均须所有环境走满 20 秒且前向速度 RMSE 达标。合格模型再比较 `gait_diagnostics` 中的有效换脚率、左右单支撑占比、逐环境支撑不对称度和腾空占比。缺少有效转移时换脚率记为 null。训练高台筛选优先使用扣除交替奖励的 `Train/mean_reward_without_alternation`，旧日志使用原总奖励。续训以 50 轮滚动中位数的第 90 百分位向下放宽其绝对值的 10% 作为高台阈值。确认高台后，连续 50 轮的滚动中位数低于高台阈值时，报告该段起始轮次。该信号用于定位需要回放的区间。

### 从零训练 G1 步态 A / B

在 4090 的仓库根目录启动任一组。下肢位置与 PD 增益联合训练从零启动时默认采用 B，显式对照入口仍使用 A 或 B。默认 2048 个环境、种子 42、累计 3000 次 PPO 更新。

```bash
bash script/train_g1_gait.sh A
bash script/train_g1_gait.sh B
```

A 的落脚前移权重为 0.06，摆动踝相对支撑踝的抬高目标在 150 ms 内升到 5 cm。B 使用 8 cm 相对抬高目标，默认将落脚前移权重设为 0，可加 `--foot-progression-weight 0.06` 跑对照。B 使用 0.8 s 步态时钟、0.5 周期左右相位差、55% 支撑相，并对两脚的接触匹配分数求和，权重为 0.18。相位的正弦和余弦进入策略、历史和价值观测。两组的抬高误差权重均为 −20，并沿用支撑脚防滑项。[Unitree G1 相位与接触示例](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_env.py)

脚本会创建独立运行目录并记录 `gait` 模式。可用 `--num_envs`、`--max_iterations` 和 `--output_dir` 做短测。回放为两组输出相同的完成率、速度误差和步态统计，新增 `foot_overtake_rate` 和 `mean_overtake_lead_m`。步态指标应结合完成率与跟踪误差比较。

### G1 固定 2.0 m/s 直行追踪

`bash script/train_g1_speed2.sh` 使用默认相位步态从零训练。前向速度指令固定为 2.0 m/s，侧向速度和偏航角速度均为 0。训练保留原平地速度跟踪奖励，输出位于 `motion_ws/runs/g1_gain/tracking_2ms_*`。可选 `--resume` 会加载指定 checkpoint 的策略、优化器和步态设置，再应用新的速度指令。`--preflight --num_envs 32` 检查指令和一次仿真步，跳过 PPO 更新。

训练后可以单独评价 2.0 m/s，也可为 `--speeds` 传入多档速度。默认评估档位仍为 0.5 和 1.0 m/s。

```bash
bash lets_go.sh -- bash script/g1_gain.sh evaluate --checkpoint /path/to/model.pt --speeds 2.0
```

## AutoDL RTX PRO 6000 上的 G1 固定 PD 基线

克隆 5090 实例后沿用 `motion_ws/env`、同级 IsaacLab v2.3.0 工作树和 NVIDIA 无头 Vulkan ICD。进入训练 Shell 后先运行预检。预检初始化 2048 个官方 G1 平地环境，执行一次策略推理和仿真步，然后退出。

```bash
bash lets_go.sh
bash script/check_autodl_pro6000.sh
bash script/g1_baseline.sh train --max_iterations 200 --output_dir runs/g1_fixed_pd/pro6000_baseline_200
```

训练输出目录需要尚未创建或为空。评测使用同一 checkpoint 跑 0.5 和 1.0 m/s 两档直行。

```bash
bash script/g1_baseline.sh evaluate --checkpoint runs/g1_fixed_pd/pro6000_baseline_200/model_199.pt
```

## G1 零熵联合训练

从随机初始化开始，沿用 Go2 零熵组的 PPO 配置、五帧状态估计器和双 Actor。G1 策略输出 37 维关节位置和 24 维下肢增益偏移。髋、膝、踝的增益以原生隐式 PD 为中心，限制在各自原生值的 0.5–1.5 倍，每策略步的 `Kp/Kd` 变化上限为 1.0/0.1。保留 G1 平地任务的指令和跌倒条件。动作变化惩罚使用实际执行动作，另加入增益变化惩罚。

在 `bash lets_go.sh` 启动的环境里先做一次 32 环境的 PPO 冒烟，再启动正式训练。正式训练默认 2,048 个环境、种子 42，每 50 轮保存一次。

```bash
bash script/g1_gain.sh train --num_envs 32 --max_iterations 1
run=runs/g1_gain/zero_entropy_3000
bash script/g1_gain.sh train --max_iterations 3000 --output_dir "$run"
bash script/g1_gain.sh candidates --run_dir "$run"
```

候选脚本用 50 轮滑动回报中位数寻找持续约 100 轮的高台，给出高台前段的 2–3 个 checkpoint，并排除躯干触地终止率中位数上升超过 5 个百分点的窗口。把输出的模型路径交给回放脚本。以下 checkpoint 轮次和两档 RMSE 上限为示例，实验前应确定上限。回放写出各档的汇总和实际速度时序，并报告双档均通过的最早候选。

```bash
bash script/g1_gain.sh evaluate --checkpoint "$run/model_600.pt" "$run/model_650.pt" \
  --max-rmse 0.20 0.30
```

用通过回放的联合训练 checkpoint 续训。保留原 checkpoint 同级的 `params/`。续训恢复优化器和归一化统计，重新启动仿真，`--max_iterations 3000` 表示总共 3000 次更新。

```bash
bash script/g1_gain.sh train --resume "$run/model_600.pt" --max_iterations 3000 \
  --output_dir runs/g1_gain/zero_entropy_branch_3000
```

已通过两档固定指令回放的第 200 轮模型有专用续训入口。续训从第 201 轮跑到第 2999 轮，每轮终端日志末尾显示累计完成的 PPO 更新次数。每次启动默认使用新的 `motion_ws/runs/g1_gain/zero_entropy_from200_3000_<时间戳>/`，也可用 `--output_dir` 指定空目录。

```bash
bash script/train_g1_from200.sh
```

### G1 固定 PD 对照

联合训练在约第 410–479 轮出现过步态退化。对照组从头训练，使用同样的 G1 平地奖励、指令、位置动作、五帧估计器、零熵 PPO、种子和预算。原生 `Kp/Kd` 固定，策略及 PPO 只处理 37 维位置动作，上一动作观测中的 24 维增益偏移保持为零。官方 200 轮基线仍可用于环境验证。

```bash
control="runs/g1_fixed_pd_control/seed42_$(date +%Y%m%d-%H%M%S)"
bash script/g1_gain.sh train --fixed-pd --max_iterations 3000 --output_dir "$control"
```

对照组与首跑联合组按相同累计轮次比较，重点检查第 350–500 轮。两组都用 `g1_gain.sh evaluate` 回放，每档 32 个环境、20 秒，速度为 0.5 和 1.0 m/s。比较回合长度、躯干触地率和速度跟踪。若只有可变增益组退化，再检查实际增益、变化限幅和踝部力矩饱和。

### G1 全关节增益对照

三组共用 111 维上一动作观测，固定关节的增益偏移填零。调用 `--gain-scope` 选择固定 PD（37 维动作）、下肢可变增益（61 维）或全关节可变增益（111 维）。全关节组覆盖双腿、躯干、肩、肘和手指。各关节以原生增益为中心，范围为原生值的 0.5–1.5 倍，每步变化上限为 `Kp/Kd=1.0/0.1`。旧 checkpoint 使用原有观测布局，续训从 checkpoint 同级的 `params/` 恢复布局和控制范围。

```bash
study="runs/g1_gain_scope/seed42_$(date +%Y%m%d-%H%M%S)"
for scope in fixed lower full; do
    bash script/g1_gain.sh train --gain-scope "$scope" --max_iterations 3000 \
      --output_dir "$study/$scope" || break
done
```

运行 `g1_gain.sh evaluate --checkpoint` 评测各组的同轮 checkpoint。双档完成率与前向 RMSE 沿用此前标准。汇总还会记录各关节组的实际增益均值、偏移绝对值均值、增益边界占比，以及策略步末估计力矩请求达到执行器上限的比例。

### G1 网格视频

服务器的 Isaac Sim 5.1 与 595 系列驱动组合在启动 RTX 视口时可能退出。可用无窗口 Isaac Lab 回放导出原始 USD 网格及逐帧连杆姿态，再用有 EGL 的 Linux 环境生成 MP4。外部渲染环境需要 `moderngl`、`numpy`、`Pillow`、`imageio` 和 `imageio-ffmpeg`。在 Mesa 上可设置 `LIBGL_ALWAYS_SOFTWARE=1`。

```bash
bash script/record_g1.sh --mesh-data --checkpoint runs/g1_gain/20261212-013334-104963/model_300.pt \
  --speed 1.0 --output g1_300_1ms.npz
LIBGL_ALWAYS_SOFTWARE=1 bash script/render_g1_mesh.sh \
  --input g1_300_1ms.npz --output g1_300_1ms.mp4
```

## 首轮实验与调参判据

首轮直接正式训练，使用已有 Go2 平地场景。训练前只检查实现正确性。已有 2,048 个环境、120 次迭代的固定 PD 记录用于估算吞吐，末段平均回合长度或训练日志中的速度误差不能代替固定指令评测。沿用 headless 训练，可视化演示可复用同一 checkpoint。

### 论文参照

使用 GainAdaptor 表 IV 的两个速度点、三个指标。Go2 平地保留状态估计器和增益 Actor，最接近论文无地形分类器组 NC。下列数字来自 Go1 的 Isaac Gym 仿真。完整模型含分类器，列在表中便于对照。原文未给跨机器人等效阈值或这些点的误差条。[论文表 IV 与式 (8)](https://arxiv.org/pdf/2412.09520#page=5)

| 前进指令 (m/s) | Go1 方法 | 速度 RMSE (m/s) | 平均关节力矩 (N·m) | 平均关节机械功率 (W) |
|---:|---|---:|---:|---:|
| 1.0 | 固定增益基线 | 0.1068 | 3.6856 | 7.9383 |
| 1.0 | NC | 0.1677 | 2.8549 | 4.9225 |
| 1.0 | 完整模型 | 0.0782 | 2.6876 | 3.2813 |
| 2.0 | 固定增益基线 | 0.2818 | 4.2298 | 17.9411 |
| 2.0 | NC | 0.2223 | 3.8447 | 11.7928 |
| 2.0 | 完整模型 | 0.1975 | 3.6754 | 10.3694 |

### Go2 的测量约定

- 以相同 checkpoint 和评估种子分别运行恒定 1.0 和 2.0 m/s，侧移和偏航指令为零。使用确定性策略。两个速度分别报告，包含起步段。每个环境只统计首次回合，包含终止步，排除自动重置后的新回合。
- 速度误差采用机身坐标系前向速度，先对有效样本累计平方误差，再开方。报告每个速度点的有效样本数、回合时长、完成数与提前终止数，同时保留早倒回合的有效样本。回合过短时，低力矩和低功率不能单独作为成功依据。
- 力矩按每个物理子步对 12 个关节的实际施加力矩取绝对值求均值，功率用同一子步相同关节的力矩和角速度，计算 mean(abs(tau * dq))。分别对有效时间样本汇总。正负关节功率或左右腿力矩不能互相抵消。这里的 W 是每关节机械功率，电池续航属于论文另行开展的实机实验。
- 每个速度点列出三个 Go2 实测值、NC 参照值以及差值或比值。附代表性膝关节 Kp、Kd、请求与施加力矩和实际速度时序，检查增益对执行器的影响。分类准确率和多地形实机指标需要本项目范围外的分类器、地形或硬件。

### 如何决定是否投入调参时间

| 首轮观测 | 决策 |
|---|---|
| 两个速度都能持续跟踪，三个指标与 NC 的差值可由回放、种子波动和平台差异合理解释 | 保留首轮参数，用另一个训练种子验证；记录各次运行的结果。接近 NC 只支持 Go2 可行性。 |
| 单速或单项表现持续偏离 | 先复核采样、单位和回放。跟踪偏差优先查指令覆盖、跟踪奖励及执行器饱和；力矩或功率偏大优先查增益范围、关节速度和增益平滑项。一次只改变一项，复用评估命令和种子。 |
| 两个速度均难以行走、频繁早倒，或训练长时间停滞 | 先查联合动作、梯度、重置及 actuator 路径；再用同一环境固定基础增益做对照。固定增益能学会时优先测试增益分支的探索尺度和限制。两组都失败时先查共有配置。 |
| 功率下降但跟踪或完成率变差 | 并列报告取舍。要判断 Go2 上学习增益是否优于固定增益，需要相同训练预算、指令分布和评估种子的 Go2 对照实验。 |

阈值属于项目决策，当前没有证据支持跨平台统一百分比。首轮输出保留逐速度的原始数据；对边界结果，先比较重复运行之间的波动，再决定是否开展针对性预实验。

## 训练实现与可复现设置

代码针对 Isaac Lab v2.3.0（3c6e67bb）、Isaac Sim 5.1.0、rsl-rl-lib 3.0.1、Python 3.11 与 PyTorch 2.7。新任务在本项目内注册，沿用 Isaac Lab 的 ManagerBasedRLEnv 和显式 DCMotor。相邻的 IsaacLab 工作树提供源码参照，脚本用当前解释器已安装的 Isaac Lab 启动。

| 设置 | 首轮取值与依据 |
|---|---|
| 动作与电机 | 12 个位置、12 个刚度、12 个阻尼动作。位置偏移系数 0.25，增益偏移系数 0.5，均以固定参考值为基准。Go2 基础增益 25 和 0.5 来自已跑通的电机配置。初始刚度范围 [1,60]、阻尼范围 [0.05,4] 是工程选择。物理子步沿用原电机力矩限制。 |
| 网络输入 | 当前观测 69 维，包含机身角速度、投影重力、速度指令、相对关节位置、相对关节速度和 36 维上一动作。估计器读取 5 帧历史，预测 3 维机身线速度和 16 维潜变量。两个 Actor 读取当前帧、速度估计与潜变量均值。Critic 用 69 维当前帧和 3 维真实机身线速度，真实线速度还用于估计器监督。 |
| 网络与采样 | 两个独立 Actor 和一个 Critic 的隐藏层均为 [512,256,128]，估计器为 [256,128]。高斯动作的初始标准差取位置 1.0、增益 0.25。联合对数概率和熵对全部 36 维求和；rollout 存原始采样动作。 |
| 更新 | 采用表 II 的 Adam、学习率 0.001、clip 0.2、γ 0.99、GAE λ 0.95 和价值系数 1。新训练默认熵系数为 0，仍用高斯采样。每环境 24 步，每批 5 个 epoch、4 个 minibatch。项目选择固定学习率、辅助损失权重 1、潜变量 KL 系数 0.01。PPO 和估计器在同一个 minibatch 反传。每轮 PPO 完成后更新输入归一化统计。 |
| 环境与奖励 | 前进指令训练范围覆盖 [0,2] m/s。沿用平地场景、原有控制周期和终止条件。逐项定义表 I 奖励；功率奖励对关节求和，评估报告每关节均值。足高目标按接触区分支撑 0 m、摆动 0.08 m，机身高度目标 0.34 m。这些高度和指令范围是 Go2 适配。 |

## 运行命令

在仓库根目录、已安装上述训练栈的环境中运行。默认首轮使用 2,048 个环境、种子 42；3,000 次为初始预算，收敛情况由评估判断。训练和评估各使用新目录。恢复训练和回放都需要保留 checkpoint 同级的 params/。

新训练默认使用限幅后的关节目标和 PD 增益作为上一动作观测（`--previous-action executed`），以原始动作单位表示。动作变化惩罚也使用限幅后的命令（`--action-rate effective`）。新训和续训的熵奖励系数都默认为 `0`，小熵对照可显式传入 `--entropy-coef`。续训默认沿用 checkpoint 保存的动作变化惩罚和观测模式。运行目录中的 run.json 记录生效配置。

~~~bash
bash script/train_gain.sh --headless --num_envs 2048 --seed 42 \
  --max_iterations 3000 --log_dir runs/go2_gain/seed42

bash script/evaluate_gain.sh --headless \
  --checkpoint runs/go2_gain/seed42/model_2999.pt \
  --num_envs 64 --seed 42 --duration_s 20 --output_dir runs/go2_eval/seed42
~~~

中断后以实际保存的模型为准，指定目标总迭代数。例如从第 1501 次更新完成后保存的 checkpoint 继续：

~~~bash
bash script/train_gain.sh --headless --resume runs/go2_gain/seed42/model_1500.pt \
  --max_iterations 3000 --log_dir runs/go2_gain/seed42_resume
~~~

本地 CPU 验证（从仓库根目录，使用装有 PyTorch 和 rsl-rl-lib 3.0.1 的解释器）：

~~~bash
bash script/test_gain.sh
~~~

评估目录的 summary.json 汇总各速度点。comparison.csv 逐项列出 Go2 实测值、论文 Go1 NC 值与差值（Go2 减去 Go1 NC）；未发表的速度点留空参照列。speed_1.0/ 和 speed_2.0/ 各保存环境配置、逐回合 episodes.csv 和首个环境的 joint_trace.csv。可以离线生成速度、刚度、阻尼与力矩曲线：

~~~bash
bash script/plot_gain.sh runs/go2_eval/seed42/speed_1.0/joint_trace.csv
bash script/plot_gain.sh runs/go2_eval/seed42/speed_2.0/joint_trace.csv
~~~

图像默认写到 CSV 同目录的 joint_trace.png。CPU 测试从相邻的 ../IsaacLab 加载真实 v2.3.0 电机源码；源码在其他目录时请设置 ISAACLAB_PATH。续训恢复模型、归一化统计、优化器与迭代编号，重新初始化仿真场景。

### PPO 概率一致性故障

若训练日志出现 PPO_RATIO_DIAGNOSTICS，该行记录首个 minibatch 里偏差最大的样本，包括采样时和更新前重算的对数概率、动作均值与标准差、原始及归一化观测的幅度和非有限值计数。训练会保留 Python traceback 并返回非零状态。日志里的 env 错误或回合终止指标用于描述环境，程序退出要结合 traceback 和 checkpoint 编号判断。

Go2 首轮曾遇到千万量级的有限观测与动作，使同一网络以不同批大小计算时产生足以改变概率比的 FP32 舍入差。Actor 与 Critic 的归一化输入现限于 ±10，关节位置目标限制在 Go2 的软关节限位内。PPO 继续保存原始采样，概率一致性阈值仍为 0.03。断点可加载原 checkpoint 的网络和优化器。

## 候选策略复现

目前的候选来自同一轮零熵与小熵对照。两组都从先前限速组的 `model_600.pt` 续训，继续使用种子 42、2,048 个并行环境、有效动作惩罚和已执行动作观测。每关节、每个策略步的 Kp/Kd 最大变化分别为 1.0 和 0.1。两组的熵奖励系数分别为 0 和 0.001。每组从第 601 轮续训到第 2999 轮。

### 重跑训练对照

在已激活训练环境的 AutoDL 5090 窗格执行。原始起点需连同旁边的 `params/` 一起保留。

~~~bash
cd /root/autodl-tmp/motion_ws/repos/motion_rl
start="/root/autodl-tmp/motion_ws/repos/motion_rl/runs/gain-rate-test/20261210-211817/capped/model_600.pt"
bash script/test_gain_entropy.sh "$start" 3000 \
  "/root/autodl-tmp/motion_ws/runs/gain-entropy-repro/$(date +%Y%m%d-%H%M%S)"
~~~

保存的模型与归一化、优化器状态会恢复，仿真会重新初始化。复现实验按同样的预算、配置和回放协议比较各轮结果，保留每次运行自己的候选。

### 回放已有候选

以下三份模型在每档速度下均为 32/32 走满 20 秒。速度列按 1.0 / 2.0 m/s 排列。

| 候选 | 速度 RMSE (m/s) | 平均关节力矩 (N·m) | 每关节机械功率 (W) |
|---|---:|---:|---:|
| 零熵 `model_650.pt`，低功率候选 | 0.1129 / 0.2413 | 3.28 / 5.08 | 6.70 / 20.27 |
| 零熵 `model_2550.pt`，跟踪候选 | 0.0980 / 0.2318 | 3.35 / 4.60 | 8.65 / 20.38 |
| 小熵 `model_700.pt`，当前综合候选 | 0.1108 / 0.2203 | 3.40 / 4.88 | 6.40 / 16.67 |

~~~bash
cd /root/autodl-tmp/motion_ws/repos/motion_rl
run="/root/autodl-tmp/motion_ws/runs/gain-entropy-test/20261210-224323"
out="/root/autodl-tmp/motion_ws/runs/gain-entropy-replay/$(date +%Y%m%d-%H%M%S)"
for candidate in zero_entropy/model_650.pt zero_entropy/model_2550.pt small_entropy/model_700.pt; do
  label="${candidate%%/*}-$(basename "$candidate" .pt)"
  bash script/evaluate_gain.sh --headless --checkpoint "$run/$candidate" \
    --speeds 1.0 2.0 --num_envs 32 --seed 42 --duration_s 20 \
    --output_dir "$out/$label"
done
~~~

历史回放分别位于 `/root/autodl-tmp/motion_ws/runs/go2-eval-zero-vs-capped.B2xT1L/` 和 `/root/autodl-tmp/motion_ws/runs/go2-small-entropy-eval.DtwQb6/`。评价规则见 [AGENTS.md](AGENTS.md#go2-策略评价标准)。
