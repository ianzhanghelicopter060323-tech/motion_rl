# G1 泥地仿真环境 E1–E5 全流程实验总分析与验收汇总报告（终版勘误）

- **任务 ID**：`motion-rl-e1-e5-20261223-185204-d912`
- **代码仓与基线**：`/home/ian/motion_rl`（`patent@bae0704`，未修改已有训练代码/配置/权重，未提交/推送，未启动新训练；项目根 `MUJOCO_LOG.TXT` 已移入结果目录）
- **全部产物根目录**：`/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/`

## 1. 五阶段总览与严格阶段判定（`通过 / 未通过 / 证据不足`）

| 阶段 | 核心交付物与入口脚本 | 关键量化证据（均以最新复核表为准） | 阶段判定 |
|---|---|---|---|
| **E1 本构 CPU 基线** | `script/run_e1_e2_cpu.sh` → `E1_baseline/` | `9/9 pytest` 通过；D4-A 竖直悬空/压入/保持/拔出/离泥与步长收敛闭合；三维仅限直线往返至原点。 | **通过**（竖直 D4-A 数值实现） |
| **E2 图 S12(b) 零调参验证** | `script/run_e1_e2_cpu.sh` → `E2_validation/` | 基于 400 dpi PDF 数字化复现性检查，缺原始实测数据与独立留出工况，无法完成 Level 2 吸力定量验收。 | **证据不足**（后续按探索性分支推进） |
| **E3a 服务器子步采力** | `script/collect_g1_mud_loads.sh` → `E3a_server_loads/` | RTX 5090 真实 Isaac Lab 5.1 采完 `exp09_m699` / `exp10_m399` × `0.5/1.0/2.0 m/s`（`4 envs, 8s, seed 42`），27/27 SHA256 通过，牛顿后向差分 RMS `0.000208~0.000568 N`，`other=0 N`。 | **通过**（Codex 已验收） |
| **E3b 单足承载筛选（v1+v2）** | `script/run_e3b_v2.sh` → `E3b_v2/`（保留 v1 `E3b_bearing/`） | `6/6 pytest` 通过；1,026 个全环境双脚整步（`E3b_v2`）：原文献 `W=25%` 最差沉陷 `13.00~27.24 mm`，仅 `exp10 0.5/1.0 m/s` 综合通过，`exp09` 三档仍有 `63/42/1` 步末速 `>20 mm/s`、`exp10 2.0 m/s` 有 `14` 步超速；`W=35%/45%` 全 6 组 `non_bearing`。全步实测综合通过上界 `k_pass`（`0` 超深/`0` 超速）：`exp09` `3.1562/2.4062/1.1000`，`exp10` `0.7781/0.7063/1.2937`（`k` 不等同于含水率 `W%`；末速可能非单调）。 | **通过**（仅限探索性单足筛选，不代表整机通过） |
| **E4 刚地核对 + 泥地耦合（v1+v2）** | `script/run_e4_rigid_replay.sh` → `E4_rigid_replay/`；`script/run_e4_coupling_v2.sh` → `E4_coupling_v2/`（保留 v1 失败案例 `E4_coupling/`） | 刚地 6 工况 MuJoCo CPU 回放（`2/2 unittest` 通过，44 刚体/37 关节 BFS↔DFS 映射，`32.238927 kg`；`exp10 2m/s` 侧漂 `-10.79 m`，`0.5m/s` `9.96 s` 跌倒，成因假设未经隔离）。泥地关闭刚地面（零隐藏支撑），8 分区 D4-A + 有界切向工程对照：快照比特级复现 `diff=0.0`；`dt: 1.0→0.5→0.25 ms` 牛顿残差 `0.033→0.020→0.001 N`（旧 E4 报告 `dt` 已勘误为 `1.0→0.5 ms`）。`exp09_v10_k3.5_truelift` 在 `0.6 s` 窗内含 3 次离泥总负冲量 `0.41733 vs 0.12562 N·s`（首次快照后 `6 ms` 净负冲量 `0.17730 vs 0.05264 N·s`，同期右足均力 `451.62 vs 451.45 N`），两踝相对高度 `77.715 / 73.227 mm`；因快照初态已在拔出中，**不能**证明完整拔脚代价或增益可行域变化。明确标注 `0.6 kg` 隐式黏性缩放与原 E1/E3 模型差异。 | **证据不足 / 部分通过**（数值耦合与快照可复现性通过；完整拔脚代价与未缩放原模型验证尚未闭环） |
| **E5 闭环连续行走与回送 E3** | `script/run_e5_closed_loop.sh` → `E5_closed_loop/` | 原 16 组 + 2 组补试（共 18 组：2 刚地 + 16 泥地），全部 18 份 `traces/*.npz`、逐步表 `e5_per_step_events.csv`、同窗回送 `e5_to_e3b_feedback.csv` 及 7 段同步 MP4 视频均已落盘。**16 组泥地中 12 组跌倒**；走满 `5.00 s` 的 4 组（`e09_v10_suff_k3.5_{s42,s43,dt0.5ms,nosuc}`）末位 `|侧漂| = 2.926~4.719 m`，且 3 组沉陷 `> 40 mm`（`40.1 / 42.0 / 51.2 mm`）；`e09_v10_suff_k3.5_s42` 同一完整步窗闭环沉陷 `21.50 mm` vs E3b 单足复核 `6.37 mm`（单足筛选不可推断整机通过）。工况名中 `suff/lim/crit` 仅为前置分组标签，非验收结论。 | **未通过**（直行与稳定承载均未通过；已完成闭环演示、失效边界留证与全时序落盘） |

## 2. 结论边界严格区分

1. **文献本身直接给出的事实**：
   - Chen et al. (2026) Table S1 提供 `W=25/35/45%` 竖直拟合参数；Table S2 水平指数（`n=0.12`）与 Fig. 8(b) 存在已知矛盾；E2 因缺原始实测曲线仍为 `证据不足`。
2. **本轮 G1 仿真筛选与演示中观察到的现象**（属仿真结果，非文献直接支持）：
   - 在 E3b_v2 单足筛选中，原文献 `W=25%` 仅在 `exp10 0.5/1.0 m/s` 满足全步综合判据，其余 4 组存在超速步（`63/42/1/14` 步）；`W=35%/45%` 全 6 组均 `non_bearing`。
   - 在 E4_v2 稳定化耦合模型中，快照复现 `diff=0.0`，`dt` 收敛至 `0.001 N` 残差，关闭有界切向工程对照后立即跌倒；但受限于初态已在拔出中及 `0.6 kg` 隐式黏性缩放，尚不能说明完整拔脚代价或增益可行域变化。
   - 在 E5 闭环演示中，16 组泥地 12 组跌倒，走满 4 组均伴随 `2.926~4.719 m` 侧漂且 3 组超 `40 mm` 沉陷；对跌倒/冲击成因及不同策略稳定性优劣不作未经隔离实验支持的定论。
3. **待实物验证与后续解决的工程假设**：
   - `k` 强度缩放为人工外推（不等同于实际含水率 `W%`）；
   - E2 吸力模型、足底 8 分区离散、有界切向工程对照、`0.6 kg` 踝连杆隐式黏性缩放及 MuJoCo vs PhysX 平台差异均待后续更高保真求解器与实物实验标定。

## 3. 完整产物与可重复入口索引

- E1/E2：`bash script/run_e1_e2_cpu.sh` → `runs/muddy_model_CPU_results/E1_E5/{E1_baseline,E2_validation}/`
- E3a 真实服务器载荷：`script/collect_g1_mud_loads.sh` → `runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/`（`sha256sums.txt` 27/27 OK）
- E3b 单足筛选：`bash script/run_e3b_bearing.sh`（v1）/ `bash script/run_e3b_v2.sh`（v2）→ `runs/muddy_model_CPU_results/E1_E5/{E3b_bearing,E3b_v2}/`
- E4 刚地与泥地耦合：`bash script/run_e4_rigid_replay.sh` / `bash script/run_e4_coupling.sh` / `bash script/run_e4_coupling_v2.sh` → `runs/muddy_model_CPU_results/E1_E5/{E4_rigid_replay,E4_coupling,E4_coupling_v2}/`
- E5 闭环与视频：`bash script/run_e5_closed_loop.sh` → `runs/muddy_model_CPU_results/E1_E5/E5_closed_loop/`
