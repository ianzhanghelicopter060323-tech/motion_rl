# G1 泥地五阶段实验 · 批次 ① 报告（E1 复跑、E2 复现性核查、E3–E5 环境审计）

- **任务号**：`motion-rl-e1-e5-20261223-185204-d912`
- **仓库与分支**：`/home/ian/motion_rl`（`patent@bae0704`，未提交、未推送、未改已有训练配置、未启动新训练）
- **复跑入口**：`bash script/run_e1_e2_cpu.sh [输出根目录]`（默认输出至 `/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/`）
- **批次 ① 各阶段状态**：
  - **E1 基线复跑**：**通过**（9/9 pytest 通过，全部输出至独立目录 `E1_E5/E1_baseline`，未覆盖原 E1 成果）
  - **E2 文献定量复现**：**证据不足**（完成 Fig. S12(b) 单工况零调参复现性检查，不伪造留出验收）
  - **E3–E5 运行环境与权重核查**：**已查清**（本机无 Isaac Sim，但两目标权重与云端真实 IsaacLab 回放 `.npz` 完整存在，附隔离 MuJoCo CPU 动力学交叉路线建议）

---

## 1. E1 基线复跑确认（`E1_E5/E1_baseline/`）

- 执行 `bash script/run_e1_e2_cpu.sh`：
  - `python3 -m pytest -v test_muddy_cpu.py`：**9/9 PASSED（0.41 s）**；
  - `experiments.py` 使用备份输入 `runs/muddy_model_CPU_results/inputs/` 完整复跑，生成 19 份 CSV、4 张 PNG 与 `summary.json`，核心指标（V1 25% `J_- = 25.649957 N·s`, `W = -1.898786 J`；H2 `table W = -5.371222 J`）与既有 E1 验收基线一致。

---

## 2. E2 阶段：工况清单与 Chen 2026 Fig. S12(b) 零调参复现性检查

### 2.1 文献工况清单（严格区分可识别输入与不可识别项）

| 文献与图号 | 足型与泥样 | 含水率 | 运动输入可识别性 | E2 用途与限制 |
|---|---|---|---|---|
| **Chen 2026 Fig. S12(b)-(c)**<br>（1D 竖直平板对比） | 水平平板；粘土:砂=3:1（Sea Mix 6 + 150–600 μm 硅砂），槽 $28\times 23\times 15\ \mathrm{cm}$ | $W=25\%$ | **部分可识别**：由 Fig. S12(c) 读最大深 $z_{\max}=14.0\ \mathrm{mm}$；由 Fig. S12(b) Linear 红线读时间节点 $t_{\text{push}}=0.96\ \mathrm{s},\ t_{\text{ret}}=7.42\ \mathrm{s},\ t_{\text{geo}}=8.02\ \mathrm{s}$（$u_{\text{push}}\approx 14.58\ \mathrm{mm/s},\ u_{\text{ret}}\approx -23.33\ \mathrm{mm/s}$）；**缺失原始传感器时序、板面积与 $L_c/T_r/\nu$** | **主复现性检查工况**（单工况，不可拆分留出） |
| **Chen 2026 Fig. 9(c)**<br>（整足 3D 中速压入） | 平底足 $80\times 65\times 26\ \mathrm{mm}$ | $W=25\%$ | **不可识别**：仅给标称速度 `0.2 m/s`，缺失 100 Hz 动捕 $(x,y,z,\text{姿态})$ 轨迹 | 仅作趋势参考，不可做 E2 轨迹回放 |
| **Chen 2024 Fig. 6**<br>（`arXiv:2403.02617v1`） | Cuboid 块体；同尺寸槽与粘土/砂配比 | $W=25\%$ | 仅提供“匀速压入→定深保持 6 s→等速拔出”实验协议参考；**使用 Maxwell + 二阶滤波器模型，两篇参数不可混用** | 仅作协议对照，不混用参数 |

### 2.2 Fig. S12(b) 数字化标定与零调参复现结果（`E1_E5/E2_validation/`）

- **数字化来源与不确定度**：由 `chen2026.pdf` 第 19 页以 `400 dpi` 渲染裁剪（`inputs/figS12_bc_400dpi.png`），按坐标框像素（`x0=186, x1=890, y0=84, y1=630`）与 4 个主刻度线线性标定（`74.15 px/s`, `15600 px/MPa`），实测黑线中位线宽 `5 px`，对应半线宽读图不确定度 **`±0.160 kPa`**。提取结果保存于 `figS12b_digitized.csv`。
- **零调参仿真设置**：直接使用既有 `VerticalD4AModel` + 表 S1 $W=25\%$ + 既定未标定假设（$L_c=0.080\ \mathrm{m},\ T_r=1.0\ \mathrm{s},\ \nu=0.02\ \mathrm{s^{-1}}$），**未针对 Fig. S12(b) 调整任何参数**。输出叠图与残差图 `fig_E2_S12b_overlay_and_residual.png`、`e2_figS12b_metrics.csv`、`e2_figS12b_residuals.csv`。

| 指标（均以应力 kPa / kPa·s 计） | Fig. S12(b) 实测黑线 | 论文模型绿线 | 本端 D4-A（`Y=table`） | 本端 D4-A（`Y=derived`） |
|---|---:|---:|---:|---:|
| 保持末段均值（5.42–7.32 s, kPa） | **9.406** | 9.679 | **9.717** | 9.717 |
| 拔出负应力峰值（kPa） | **-10.513** | -10.096 | **-11.509** | -11.773 |
| 拔出负应力时间积分 $J_-$（kPa·s） | **6.864** | 7.032 | **2.414** | 2.501 |
| 释放时刻（进入 `-1 kPa` 噪声带, s） | **8.42** | ~8.42 | **8.00**（几何 `8.02 s`） | 8.00 |
| 接触段 RMSE（0–8.02 s, vs 实测, kPa） | — | — | **1.131** | 1.102 |
| 全程 RMSE（0–9.40 s, vs 实测, kPa） | — | 0.993 | **1.632** | 1.615 |

- **关键物理分析与结论（`证据不足`）**：
  1. **压入与 6.5 s 保持松弛段（0–7.42 s）高度吻合**：零调参下压入峰值（`15.1 vs 15.0 kPa`）、松弛衰减曲线与保持平台（`9.717 vs 9.406 kPa`，差 `+0.31 kPa`）均与实测贴合，接触段 RMSE 仅 `1.131 kPa`；
  2. **拔出与离泥尾段（7.42–9.40 s）精准暴露 D4-A 物理边界**：本端 D4-A 在 $z=0$（`8.02 s`）硬截断，而实测在 $z < 0$（Fig. S12(c) 中 `0 → -15 mm`）存在约 `0.40 s` 的颈缩拖泥残余衰减尾段，导致 D4-A 负冲量偏低（`2.414 vs 6.864 kPa·s`）且释放时刻早 `0.42 s`；
  3. **阶段裁决**：因仅有 1 组可重建轨迹的 1D 工况（无独立留出组、无原始传感器数据）且离泥尾段存在结构性截断差，**E2 判定为 `证据不足`**（仅完成透明假设下的单工况复现性检查，不冻结虚构容限）。后续 E3–E5 须以**探索性分支**明确标注该边界继续推进。

---

## 3. E3–E5 本地运行环境、权重与已有回放数据核查

| 核查项 | 本机实测状态 | 说明与影响 |
|---|---|---|
| **GPU** | `NVIDIA T600 Laptop GPU (4096 MiB, Driver 597.34)` | 仅 4 GB 显存，不足以在本机直接运行完整 Isaac Sim |
| **IsaacLab / Isaac Sim** | `/home/ian/IsaacLab` 仅有源码，**无 `_isaac_sim`**；`conda[motion-rl]` 中 `isaacsim` / `isaaclab` 均未安装 | 无法直接在本机调用 `script/evaluate_g1_motion.py` 启动 IsaacLab 仿真 |
| **Python / PyTorch** | `conda[motion-rl]`：`Python 3.11.18`, `torch 2.7.0+cpu`；系统 `python3`：`3.10.12`（numpy/scipy/matplotlib/pytest） | 可在本机 CPU 完整加载 `.pt` 策略权重做前向推理 |
| **目标 G1 权重** | **均完整存在**：<br>① `runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt`（11.86 MB，含 `params/{agent.json,env.pkl,env.yaml}`）<br>② `runs/archive/g1/10-g1-gait-refinement/seed42_20261213-212640/model_399.pt`（11.87 MB，含 `params/`） | 完整可用 |
| **已有真实 IsaacLab 回放数据** | 两个实验的 `evaluation/` 目录下**已存有完整云端 IsaacLab 回放 `.npz` 与 `.json`**（覆盖 `steady_0/0.25/0.5/0.75/1/2`, `speed_changes`, `start_stop`, `arc_left`, `arc_right`，含 `root_z, left_z, right_z, left_contact, right_contact, body_vx, heading` 等 17 字段） | **重要发现**：可直接从真实回放 `.npz` 读取 `model_699.pt` 与 `model_399.pt` 的真实步态运动学（单/双支撑时长、质心竖直加速度 $a_z = \ddot z_{\text{root}}$、步态净空、足底轨迹），但 `.npz` **不含**直接记录的足底接触力 $F_{z}$ |
| **开源 MuJoCo & G1 MJCF** | 本机暂未安装 `mujoco`，无本地 `g1*.urdf / g1*.xml` 资产 | 若需 E3/E4/E5 真实 G1 动力学（含接触力、闭环泥力外加与双足换步快照对照），建议在隔离 venv 中安装开源 `mujoco` CPU 并拉取 Unitree 官方 G1 MJCF 模型（明确标注 MuJoCo vs IsaacLab 平台差异） |

---

## 4. 请 Codex 审核并确认批次 ② 推进方案

1. 请审核本批 E1 基线复跑与 E2 Fig. S12(b) 复现性核查（`E1_E5/E2_validation/` 全部 CSV/图/JSON）；
2. 针对 **批次 ②（E3 单足自由承载）**：鉴于本机无 Isaac Sim，但完整拥有 `model_699.pt` / `model_399.pt` 的云端真实 IsaacLab 回放 `.npz`（含真实质心轨迹 $z_{\text{root}}(t)$ 与双足接触相序，可由二阶微分得真实 $m(g+a_z(t))$ 载荷历程并与 E2 拔出轨迹配对），请指示：
   - **路线 A（推荐，立即执行）**：直接基于两个权重已保存的真实 IsaacLab 回放 `.npz` 提取真实 G1 质量/几何/步态净空/支撑时长与 $m(g+a_z(t))$ 载荷包络，叠加后脚拔出吸力完成 E3 单足自由沉陷试验台与临界边界加密（文献参数、外推与硬底严格分开）；
   - **路线 B（面向 E4/E5 整机动力学）**：在本地隔离 venv 安装开源 `mujoco`（CPU）并加载 G1 MJCF 模型，实现策略权重推理或真实 G1 动力学交叉回放以推进 E4/E5，同时明确记录 MuJoCo 与 IsaacLab 的平台差异。
