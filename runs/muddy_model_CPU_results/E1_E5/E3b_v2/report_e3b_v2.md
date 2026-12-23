# E3b_v2 全步全环境单足承载复核与 E4 刚地平台差异审计报告

- **任务 ID**：`motion-rl-e1-e5-20261223-185204-d912`
- **v1 保留**：`runs/muddy_model_CPU_results/E1_E5/E3b_bearing/` 原样保留未覆盖；本报告所有产物位于 `E3b_v2/`。
- **设计参数口径**：`z_max = 40 mm`（探索性参考限值；注意 `Lc = 80 mm` 仅为本构特征长度而非实际泥层厚度），硬底对照 `z_hard = 25 mm`（单列，不计自承载），探索性安全系数 `Sf = 1.1`，`beta = F_req / (m*g)`。
- **重要声明**：缩放倍数 `k` 仅表示以文献 Table S1 `W=25%` 为基准的人工本构强度缩放，**不等同于含水率 `W%`**；全足 `cos(tilt)` 投影属于乐观面积上界，已单列 `0.75x` 部分浸入敏感性对照。

## 1. 6 组载荷包络、接触防切碎核查、净空核对与设计值（4 环境 × 双脚全覆盖）

| 工况 | 原始整步 / 15ms桥接步 | 中位 / 最长步长 (s) | 起步峰值 (N) | 稳态最大 F_req (N) | F_design (Sf=1.1, N) | beta_max / beta_des | 实际最大摆动净空 (m) | 静态 alpha_min 平/0.75 (Pa) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp09_m699/steady_0.5 | 277 / 275 | 0.12 / 0.36 | 1526.945 | 1264.909 | 1391.4 | 4.0 / 4.399 | 0.0386 | 151088.3 / 201451.1 |
| exp09_m699/steady_1 | 231 / 231 | 0.13 / 0.18 | 964.764 | 1367.425 | 1504.168 | 4.324 / 4.756 | 0.0532 | 163333.5 / 217777.9 |
| exp09_m699/steady_2 | 200 / 200 | 0.14 / 0.18 | 1359.651 | 1439.171 | 1583.088 | 4.551 / 5.006 | 0.0742 | 171903.2 / 229204.3 |
| exp10_m399/steady_0.5 | 84 / 84 | 0.325 / 0.58 | 1142.994 | 1382.518 | 1520.77 | 4.371 / 4.809 | 0.118 | 165136.3 / 220181.7 |
| exp10_m399/steady_1 | 104 / 104 | 0.275 / 0.35 | 1487.745 | 1714.187 | 1885.606 | 5.42 / 5.962 | 0.1354 | 204752.8 / 273003.7 |
| exp10_m399/steady_2 | 132 / 132 | 0.2 / 0.22 | 1188.345 | 1669.809 | 1836.79 | 5.28 / 5.808 | 0.1315 | 199452.0 / 265936.0 |

- **0.165 s 切碎排查结论**：`exp09_m699` 15 ms 零力桥接后中位支撑时长 `0.120~0.140 s`、最长 `0.360 s`（`exp10_m399` 最长 `0.580 s`），证实高频小步是策略本身步频特征而非接触力瞬时归零切碎。
- **净空与 `z_max = 40 mm` 核对**：6 组实际最大踝相对高度范围为 `0.0386~0.1354 m`（最低已低至 `38.6 mm < 40 mm`），因此 **`40 mm` 不能作为摆动净空安全余量保证**，仅作探索性深度基准。

## 2. 文献原参数（Table S1）全步全环境检验（无底 vs 25mm 硬底 vs 0.75x 部分浸入）

| 工况 | 参数组 | 底面模式 | 面积口径 | 测试步数 | 最差沉陷 (mm) | 最差余量 Mz (mm) | 最差末速 (mm/s) | 超限步 / 硬底触底步 | 综合判定 |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| exp09_m699/steady_0.5 | Lit_W25 | no_bottom | cos_tilt_optimistic | 275 | 15.46 | 24.54 | 103.23 | 0 / 0 | `non_bearing` |
| exp09_m699/steady_0.5 | Lit_W25 | hard_bottom_25mm | cos_tilt_optimistic | 275 | 15.46 | 24.54 | 103.23 | 0 / 0 | `hard_bottom_control` |
| exp09_m699/steady_0.5 | Lit_W25_075area | no_bottom | partial_0.75x_sensitivity | 275 | 22.78 | 17.22 | 147.88 | 0 / 0 | `non_bearing` |
| exp09_m699/steady_0.5 | Lit_W35 | no_bottom | cos_tilt_optimistic | 275 | 39.57 | 0.43 | 307.06 | 0 / 0 | `non_bearing` |
| exp09_m699/steady_0.5 | Lit_W35 | hard_bottom_25mm | cos_tilt_optimistic | 275 | 27.29 | 12.71 | 307.06 | 0 / 131 | `hard_bottom_control` |
| exp09_m699/steady_0.5 | Lit_W45 | no_bottom | cos_tilt_optimistic | 275 | 61.19 | -21.19 | 361.94 | 14 / 0 | `non_bearing` |
| exp09_m699/steady_0.5 | Lit_W45 | hard_bottom_25mm | cos_tilt_optimistic | 275 | 28.36 | 11.64 | 361.94 | 0 / 144 | `hard_bottom_control` |
| exp09_m699/steady_1 | Lit_W25 | no_bottom | cos_tilt_optimistic | 231 | 13.00 | 27.00 | 109.89 | 0 / 0 | `non_bearing` |
| exp09_m699/steady_1 | Lit_W25 | hard_bottom_25mm | cos_tilt_optimistic | 231 | 13.00 | 27.00 | 109.89 | 0 / 0 | `hard_bottom_control` |
| exp09_m699/steady_1 | Lit_W25_075area | no_bottom | partial_0.75x_sensitivity | 231 | 17.83 | 22.17 | 168.84 | 0 / 0 | `non_bearing` |
| exp09_m699/steady_1 | Lit_W35 | no_bottom | cos_tilt_optimistic | 231 | 37.24 | 2.76 | 389.95 | 0 / 0 | `non_bearing` |
| exp09_m699/steady_1 | Lit_W35 | hard_bottom_25mm | cos_tilt_optimistic | 231 | 28.46 | 11.54 | 389.95 | 0 / 160 | `hard_bottom_control` |
| exp09_m699/steady_1 | Lit_W45 | no_bottom | cos_tilt_optimistic | 231 | 45.91 | -5.91 | 453.76 | 64 / 0 | `non_bearing` |
| exp09_m699/steady_1 | Lit_W45 | hard_bottom_25mm | cos_tilt_optimistic | 231 | 29.42 | 10.58 | 453.76 | 0 / 192 | `hard_bottom_control` |
| exp09_m699/steady_2 | Lit_W25 | no_bottom | cos_tilt_optimistic | 200 | 14.98 | 25.02 | 29.69 | 0 / 0 | `non_bearing` |
| exp09_m699/steady_2 | Lit_W25 | hard_bottom_25mm | cos_tilt_optimistic | 200 | 14.98 | 25.02 | 29.69 | 0 / 0 | `hard_bottom_control` |
| exp09_m699/steady_2 | Lit_W25_075area | no_bottom | partial_0.75x_sensitivity | 200 | 20.58 | 19.42 | 74.58 | 0 / 0 | `non_bearing` |
| exp09_m699/steady_2 | Lit_W35 | no_bottom | cos_tilt_optimistic | 200 | 45.54 | -5.54 | 349.29 | 82 / 0 | `non_bearing` |
| exp09_m699/steady_2 | Lit_W35 | hard_bottom_25mm | cos_tilt_optimistic | 200 | 29.42 | 10.58 | 81.13 | 0 / 200 | `hard_bottom_control` |
| exp09_m699/steady_2 | Lit_W45 | no_bottom | cos_tilt_optimistic | 200 | 54.03 | -14.03 | 443.76 | 150 / 0 | `non_bearing` |
| exp09_m699/steady_2 | Lit_W45 | hard_bottom_25mm | cos_tilt_optimistic | 200 | 30.32 | 9.68 | -82.62 | 0 / 200 | `hard_bottom_control` |
| exp10_m399/steady_0.5 | Lit_W25 | no_bottom | cos_tilt_optimistic | 84 | 27.24 | 12.76 | 6.61 | 0 / 0 | `limited` |
| exp10_m399/steady_0.5 | Lit_W25 | hard_bottom_25mm | cos_tilt_optimistic | 84 | 25.30 | 14.70 | 6.61 | 0 / 6 | `hard_bottom_control` |
| exp10_m399/steady_0.5 | Lit_W25_075area | no_bottom | partial_0.75x_sensitivity | 84 | 42.23 | -2.23 | 22.21 | 6 / 0 | `non_bearing` |
| exp10_m399/steady_0.5 | Lit_W35 | no_bottom | cos_tilt_optimistic | 84 | 102.29 | -62.29 | 206.77 | 84 / 0 | `non_bearing` |
| exp10_m399/steady_0.5 | Lit_W35 | hard_bottom_25mm | cos_tilt_optimistic | 84 | 30.18 | 9.82 | 80.82 | 0 / 84 | `hard_bottom_control` |
| exp10_m399/steady_0.5 | Lit_W45 | no_bottom | cos_tilt_optimistic | 84 | 159.19 | -119.19 | 327.84 | 84 / 0 | `non_bearing` |
| exp10_m399/steady_0.5 | Lit_W45 | hard_bottom_25mm | cos_tilt_optimistic | 84 | 31.02 | 8.98 | 143.32 | 0 / 84 | `hard_bottom_control` |
| exp10_m399/steady_1 | Lit_W25 | no_bottom | cos_tilt_optimistic | 104 | 23.52 | 16.48 | -1.81 | 0 / 0 | `sufficient` |
| exp10_m399/steady_1 | Lit_W25 | hard_bottom_25mm | cos_tilt_optimistic | 104 | 23.52 | 16.48 | -1.81 | 0 / 0 | `hard_bottom_control` |
| exp10_m399/steady_1 | Lit_W25_075area | no_bottom | partial_0.75x_sensitivity | 104 | 33.32 | 6.68 | 11.12 | 0 / 0 | `limited` |
| exp10_m399/steady_1 | Lit_W35 | no_bottom | cos_tilt_optimistic | 104 | 87.77 | -47.77 | 262.60 | 104 / 0 | `non_bearing` |
| exp10_m399/steady_1 | Lit_W35 | hard_bottom_25mm | cos_tilt_optimistic | 104 | 30.10 | 9.90 | 14.42 | 0 / 104 | `hard_bottom_control` |
| exp10_m399/steady_1 | Lit_W45 | no_bottom | cos_tilt_optimistic | 104 | 114.71 | -74.71 | 402.75 | 104 / 0 | `non_bearing` |
| exp10_m399/steady_1 | Lit_W45 | hard_bottom_25mm | cos_tilt_optimistic | 104 | 30.91 | 9.09 | 61.48 | 0 / 104 | `hard_bottom_control` |
| exp10_m399/steady_2 | Lit_W25 | no_bottom | cos_tilt_optimistic | 132 | 19.56 | 20.44 | 50.04 | 0 / 0 | `non_bearing` |
| exp10_m399/steady_2 | Lit_W25 | hard_bottom_25mm | cos_tilt_optimistic | 132 | 19.56 | 20.44 | 50.04 | 0 / 0 | `hard_bottom_control` |
| exp10_m399/steady_2 | Lit_W25_075area | no_bottom | partial_0.75x_sensitivity | 132 | 26.96 | 13.04 | 104.42 | 0 / 0 | `non_bearing` |
| exp10_m399/steady_2 | Lit_W35 | no_bottom | cos_tilt_optimistic | 132 | 68.24 | -28.24 | 455.81 | 132 / 0 | `non_bearing` |
| exp10_m399/steady_2 | Lit_W35 | hard_bottom_25mm | cos_tilt_optimistic | 132 | 30.91 | 9.09 | -92.66 | 0 / 132 | `hard_bottom_control` |
| exp10_m399/steady_2 | Lit_W45 | no_bottom | cos_tilt_optimistic | 132 | 86.30 | -46.30 | 583.19 | 132 / 0 | `non_bearing` |
| exp10_m399/steady_2 | Lit_W45 | hard_bottom_25mm | cos_tilt_optimistic | 132 | 31.74 | 8.26 | -76.78 | 0 / 132 | `hard_bottom_control` |

## 3. 原文献 W=25% 对侧吸力扰动（0 / 1.0 / 1.5x，显式标注 E2 未验收，无重复扣除）

| 工况 | 吸力倍数 (Assumed) | 测试步数 | 最差沉陷 (mm) | 最差余量 Mz (mm) | 最差末速 (mm/s) | 综合判定 |
|---|---:|---:|---:|---:|---:|---|
| exp09_m699/steady_0.5 | 0.0x | 275 | 15.46 | 24.54 | 103.23 | `non_bearing` |
| exp09_m699/steady_0.5 | 1.0x | 275 | 15.46 | 24.54 | 122.02 | `non_bearing` |
| exp09_m699/steady_0.5 | 1.5x | 275 | 15.46 | 24.54 | 136.08 | `non_bearing` |
| exp09_m699/steady_1 | 0.0x | 231 | 13.00 | 27.00 | 109.89 | `non_bearing` |
| exp09_m699/steady_1 | 1.0x | 231 | 14.06 | 25.94 | 142.45 | `non_bearing` |
| exp09_m699/steady_1 | 1.5x | 231 | 14.95 | 25.05 | 158.78 | `non_bearing` |
| exp09_m699/steady_2 | 0.0x | 200 | 14.98 | 25.02 | 29.69 | `non_bearing` |
| exp09_m699/steady_2 | 1.0x | 200 | 16.44 | 23.56 | 35.80 | `non_bearing` |
| exp09_m699/steady_2 | 1.5x | 200 | 17.33 | 22.67 | 45.57 | `non_bearing` |
| exp10_m399/steady_0.5 | 0.0x | 84 | 27.24 | 12.76 | 6.61 | `limited` |
| exp10_m399/steady_0.5 | 1.0x | 84 | 27.24 | 12.76 | 6.61 | `limited` |
| exp10_m399/steady_0.5 | 1.5x | 84 | 27.24 | 12.76 | 6.61 | `limited` |
| exp10_m399/steady_1 | 0.0x | 104 | 23.52 | 16.48 | -1.81 | `sufficient` |
| exp10_m399/steady_1 | 1.0x | 104 | 24.85 | 15.15 | -1.81 | `sufficient` |
| exp10_m399/steady_1 | 1.5x | 104 | 25.65 | 14.35 | -1.81 | `limited` |
| exp10_m399/steady_2 | 0.0x | 132 | 19.56 | 20.44 | 50.04 | `non_bearing` |
| exp10_m399/steady_2 | 1.0x | 132 | 21.28 | 18.71 | 47.61 | `non_bearing` |
| exp10_m399/steady_2 | 1.5x | 132 | 22.16 | 17.84 | 46.49 | `non_bearing` |

## 4. 强度缩放 k ∈ [0.1, 4.0] 临界加密（深度临界与全步实测综合上下界分离；末速可能非单调，单点通过不代表以上均通过）

| 工况 | 深度临界 k_depth | 综合下界 k_fail (超深/超速步) | 综合全步实测通过上界 k_pass (最差沉陷/末速) | 全步实测通过 |
|---|---:|---|---|---|
| exp09_m699/steady_0.5 | 0.4906 | 3.125 (0/1) | 3.1562 (3.21 mm / 19.94 mm/s) | `True` |
| exp09_m699/steady_1 | 0.35 | 2.375 (0/1) | 2.4062 (4.79 mm / 19.89 mm/s) | `True` |
| exp09_m699/steady_2 | 0.3938 | 1.0938 (0/1) | 1.1 (13.45 mm / 19.53 mm/s) | `True` |
| exp10_m399/steady_0.5 | 0.7781 | 0.775 (1/0) | 0.7781 (39.96 mm / 19.68 mm/s) | `True` |
| exp10_m399/steady_1 | 0.6437 | 0.7031 (0/1) | 0.7063 (35.8 mm / 19.91 mm/s) | `True` |
| exp10_m399/steady_2 | 0.5234 | 1.2843 (0/1) | 1.2937 (14.57 mm / 19.52 mm/s) | `True` |

## 5. E4 刚地平台差异与侧漂审计（Isaac Lab PhysX vs MuJoCo CPU）

| 工况 | E3a PhysX P95 Fz (N) | E4 MuJoCo P95 Fz (N) | E4 存活 (s) | E4 终止原因 | E4 末位 x (m) | E4 末位侧漂 y (m) | E4 牛顿 RMS (N) |
|---|---:|---:|---:|---|---:|---:|---:|
| exp09_m699/steady_0.5 | 501.37 | 560.29 | 10.0 | none | 3.42 | -0.387 | 2.7104 |
| exp09_m699/steady_1 | 587.37 | 671.93 | 10.0 | none | 8.111 | -2.784 | 5.5567 |
| exp09_m699/steady_2 | 687.66 | 860.02 | 10.0 | none | 18.655 | -1.026 | 12.5674 |
| exp10_m399/steady_0.5 | 597.1 | 638.12 | 9.96 | root_height_collapse | 3.845 | -3.689 | 9.9084 |
| exp10_m399/steady_1 | 747.16 | 858.22 | 10.0 | none | 8.755 | -3.973 | 9.7074 |
| exp10_m399/steady_2 | 783.12 | 1089.58 | 10.0 | none | 16.392 | -10.787 | 16.7973 |

- **核查与平台差异说明**：已逐项核对 MJCF 碰撞体（仅左右脚 `ankle_roll_link/Cube` 与 `torso_link/Cube` 与原 USD 完全一致）、37 关节默认值/限位/PhysX BFS 映射、相位 `MotionPhase(adaptive)` 与加载器（与 Codex 复跑逐点一致）。`exp10 2 m/s` 10s 横移 `-10.79 m` 及 `exp10 0.5 m/s` 9.96s 跌倒（原 Isaac 归档无跌倒）的**可能成因假设**（未经隔离实验证实）包括两平台刚性接触/摩擦求解器与接触刚度差异在无全局航向反馈（`heading_command=false`）下的偏航累积；后续 E4/E5 泥地实验明确以本机 MuJoCo 刚地为同平台基线并如实记录侧漂与平台差异。
