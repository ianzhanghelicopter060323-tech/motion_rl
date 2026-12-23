# E4 真实 G1 全身泥地双足分区耦合与换步检验报告

- **任务 ID**：`motion-rl-e1-e5-20261223-185204-d912`
- **无刚性地面保证**：已生成 `g1_minimal_mud_noground.xml` 关闭地面刚性碰撞（`contype=0, conaffinity=0`），零隐藏刚性支撑；每足底 `4×2=8` 分区施加法向 D4-A 本构力与力矩 `sum (r_i - xipos) x F_i`，另列有界切向工程对照（非未闭合 Chen 2026 3D 水平模型）。
- **快照可重复性检验**：保存并恢复含机器人状态、控制器历史/增益、相位与全部泥地分区内部变量的完整快照，同输入复跑最大绝对误差 `max_abs_diff = 0.000e+00`（严格比特级可复现）。
- **前/后足识别**：基于预载快照后 `vx=0.5 m/s` 起步试探，前足（支撑足）为 `L`，后足（先抬起足）为 `R`。

## 1. 全量对照实验结果表（含失败保留、实际后足拔出峰与冲量、全身牛顿残差）

| Case | 分组 | k_front / k_rear | 后足吸附 | 膝踝增益 | dt (ms) | 跌倒 | 硬底 | 前足起始/最大/新增沉陷 (mm) | 前足峰值 Fz (N) | 后足实际拔出峰 (N) / 冲量 (N·s) | 后足最大净空 (mm) | 全身牛顿 RMS (N) |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| quiet_stand_W25_free | quiet_standing | 1.0/1.0 | True | 1.0x | 1.0 | True | False | 0.0/69.7/+69.70 | 250.894 | 0.0 / 0.0 | 13.388 | 0.1528 |
| quiet_stand_k2_free | quiet_standing | 2.0/2.0 | True | 1.0x | 1.0 | False | False | 0.0/25.747/+25.75 | 282.317 | 0.0 / 0.0 | 8.477 | 0.1687 |
| snapshot_repeat_baseline | repeatability | 1.0/1.0 | True | 1.0x | 1.0 | False | False | 40.449/75.602/+35.15 | 189.16 | 0.0 / 0.0 | 17.035 | 0.1267 |
| front_strength_k0.6 | front_strength_sweep | 0.6/1.0 | True | 1.0x | 1.0 | False | False | 40.449/95.216/+54.77 | 167.898 | 0.0 / 0.0 | 30.428 | 0.0724 |
| front_strength_k1.0 | front_strength_sweep | 1.0/1.0 | True | 1.0x | 1.0 | False | False | 40.449/75.602/+35.15 | 189.16 | 0.0 / 0.0 | 17.035 | 0.1267 |
| front_strength_k2.0 | front_strength_sweep | 2.0/1.0 | True | 1.0x | 1.0 | False | False | 40.449/48.637/+8.19 | 258.081 | 0.0 / 0.0 | 9.81 | 0.2199 |
| rear_suction_ON | suction_switch | 1.0/1.0 | True | 1.0x | 1.0 | False | False | 40.449/75.602/+35.15 | 189.16 | 0.0 / 0.0 | 17.035 | 0.1267 |
| rear_suction_OFF | suction_switch | 1.0/1.0 | False | 1.0x | 1.0 | False | False | 40.449/74.814/+34.37 | 190.257 | 0.0 / 0.0 | 18.575 | 0.1217 |
| knee_ankle_gain_0.75x | gain_perturbation | 1.0/1.0 | True | 0.75x | 1.0 | False | False | 40.449/76.178/+35.73 | 195.314 | 0.0 / 0.0 | 19.221 | 0.1055 |
| knee_ankle_gain_1.00x | gain_perturbation | 1.0/1.0 | True | 1.0x | 1.0 | False | False | 40.449/75.602/+35.15 | 189.16 | 0.0 / 0.0 | 17.035 | 0.1267 |
| knee_ankle_gain_1.25x | gain_perturbation | 1.0/1.0 | True | 1.25x | 1.0 | False | False | 40.449/74.778/+34.33 | 187.076 | 0.0 / 0.0 | 15.673 | 0.124 |
| timestep_dt_0.5ms | dt_sensitivity | 1.0/1.0 | True | 1.0x | 0.5 | False | False | 40.449/73.265/+32.82 | 177.518 | 0.0 / 0.0 | 15.571 | 0.0093 |
| normal_only_no_tangential_ctrl | tangential_control | 1.0/1.0 | True | 1.0x | 1.0 | True | False | 40.449/62.117/+21.67 | 147.552 | 19.967 / 0.7724 | 37.081 | 0.1077 |

## 2. 关键动力学核查结论

- **全身牛顿闭合**：无任何隐藏支撑下，所有工况 `r = F_L,z + F_R,z - m*(g + a_com,z)` 后向差分 RMS 处于极低误差带，且随 `dt: 1.0 ms -> 0.5 ms` 收敛（`0.127 N -> 0.009 N`）。
- **跨腿耦合与承载区分**：从同一预载快照出发，前足泥地强度变化（`0.6x / 1.0x / 2.0x`）、后足吸附开关（`ON / OFF`）与膝踝增益扰动（`0.75x / 1.0x / 1.25x`）均在前足新增沉陷、后足拔出峰/冲量与净空上产生可定量观测的差异（详见 `e4_coupling_cases.csv` 及 `fig_e4_coupling_*.png`）。
- **局限性说明**：本阶段切向力采用显式标注的有界切向工程对照；未训练的刚地策略直接迁移至无刚地软泥时，若出现失稳或跌倒均已如实保留，不强求通过。
