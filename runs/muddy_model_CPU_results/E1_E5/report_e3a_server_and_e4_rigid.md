# E3a 服务器采力打包状态与 E4 刚地 CPU 回放阶段报告

- **任务 ID**：`motion-rl-e1-e5-20261223-185204-d912`
- **记录时间**：`2026-12-23 19:56 (+08:00)`
- **备注**：因 Codex 5h 额度耗尽，本端收尾当前已完成工作并落盘，供后续恢复无缝衔接。

## 1. 服务器端（RTX 5090）E3a 采力与打包情况

- **远端独立执行目录**：`/root/autodl-tmp/e3a_d912_run`（未改动 `/root/autodl-tmp/motion_ws` 原工程与环境）
- **输入核验**：
  - `input.tar.gz` SHA256：`41740ba7c865f6b9beeca11aef55841815b033a3532f53e575ffc5f1d0f16730`（两端一致）
  - `/root/autodl-tmp/motion_ws/cache/isaac-assets/g1_minimal.usd` SHA256：`4f5e0600f24bed04d4c45b3921b6f3d7b6205463b0b1ac051cf2883dd3aaee67`（与本机官方 USD 一致）
- **冒烟与正式采力结果（全部 `4/4 completed`、`val_pass = True`、`other_body_force_max = 0.0 N`）**：
  - 注：发现多档同进程 `create_new_stage()` 在 Isaac Sim 5.1 无头模式下偶发卡死，已采用逐档独立进程采集并合并 `manifest.json`，全部 6 档于 `19:48` 完成并逐一通过 `validate_g1_loads.py`：

| 分组 | 速度档 | 有效步数 / 完成环境 | 牛顿后向差分 RMS (N) | 左足峰值 Fz (N) | 右足峰值 Fz (N) | 其他碰撞力 (N) | 校验 |
|---|---|---|---:|---:|---:|---:|---|
| `smoke` (`exp09_m699`) | `steady_1` (2s, 2 envs) | `400 / 2/2` | `0.000385` | `888.411` | `1228.441` | `0.0` | PASS |
| `exp09_m699` | `steady_0.5` (8s, 4 envs) | `1600 / 4/4` | `0.000208` | `912.761` | `1526.945` | `0.0` | PASS |
| `exp09_m699` | `steady_1` (8s, 4 envs) | `1600 / 4/4` | `0.000287` | `964.764` | `1367.425` | `0.0` | PASS |
| `exp09_m699` | `steady_2` (8s, 4 envs) | `1600 / 4/4` | `0.000441` | `1359.651` | `1439.171` | `0.0` | PASS |
| `exp10_m399` | `steady_0.5` (8s, 4 envs) | `1600 / 4/4` | `0.000407` | `1382.518` | `1233.393` | `0.0` | PASS |
| `exp10_m399` | `steady_1` (8s, 4 envs) | `1600 / 4/4` | `0.000552` | `1530.502` | `1714.189` | `0.0` | PASS |
| `exp10_m399` | `steady_2` (8s, 4 envs) | `1600 / 4/4` | `0.000568` | `1669.808` | `1564.781` | `0.0` | PASS |

- **远端打包产物（已持久化于 `/root/autodl-tmp` 数据盘）**：
  - `/root/autodl-tmp/e3a_d912_run/e3a_results.tar.gz`（大小 `22M`，内含 `exp09_m699/`、`exp10_m399/`、`logs/` 及 `sha256sums.txt`，两目录均含完整 `manifest.json`、3 档 `.npz`、`_meta.json`、`_validation.json`）
- **取回阻塞说明**：`19:49` 起拉取该 22 MB 包时，SSH 连接 `connect.bjb2.seetacloud.com:26935` 返回 `Connection timed out`（按规则未继续重试）。待网络/实例恢复或通过 AutoDL 控制台/JupyterLab 下载 `e3a_results.tar.gz` 并解压至 `/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/` 后，直接运行 `bash script/run_e3b_bearing.sh` 即可立即产出正式 E3b 分析结果。

## 2. E4 刚地准备（G1 USD → MJCF + CPU 策略回放）已完成

- **新增代码与入口**：
  - `/home/ian/motion_rl/src/muddy_model_CPU_test/e4_mujoco/usd_to_mjcf.py`（从官方 `g1_minimal.usd` 无网格精确提取 44 刚体惯量、6 固定关节、37 旋转关节及 3 个碰撞盒 `left/right_ankle_roll_link/Cube` 与 `torso_link/Cube`，总质量 `32.238927 kg`，通过 `frame_norm._mean/_std` 数学验证 PhysX BFS 37 关节顺序与 MuJoCo DFS 映射，采用 `<general>` 隐式 PD 执行器与 `integrator="implicitfast"`）
  - `/home/ian/motion_rl/src/muddy_model_CPU_test/e4_mujoco/policy_replay.py`（纯 CPU `torch + mujoco` 完整复现 `DualActorCritic`、5 帧 FIFO 历史、`EmpiricalNormalization(eps=1e-2)` + 固定指令缩放 `(2.0, 1.0, 1.0)`、`MotionPhase(adaptive)` 与 `G1JointGainAction` 限速可变刚度/阻尼）
  - `/home/ian/motion_rl/src/muddy_model_CPU_test/e4_mujoco/run_e4_rigid_replay.py`、`test_e4_mujoco.py`（`2/2 unittest` 通过）及 `/home/ian/motion_rl/script/run_e4_rigid_replay.sh`（含便携依赖安装说明）
- **6 组刚地 CPU 回放结果**（输出目录 `/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E4_rigid_replay/`，`dt=0.005s, decimation=4, duration=10.0s`）：

| Checkpoint | 速度档 | 存活时间 (s) | 稳态平均 `vx_b` (m/s) | 稳态平均 `root_z` (m) | 稳态峰值 Fz L/R (N) | 牛顿后向差分 RMS (N) |
|---|---|---:|---:|---:|---:|---:|
| `exp09_m699` | `steady_0.5` | `10.00` | `0.3463` | `0.7186` | `717.1 / 1548.1` | `2.7104` |
| `exp09_m699` | `steady_1` | `10.00` | `0.9023` | `0.7167` | `992.0 / 1250.8` | `5.5567` |
| `exp09_m699` | `steady_2` | `10.00` | `1.9836` | `0.7102` | `1169.0 / 1283.6` | `12.5674` |
| `exp10_m399` | `steady_0.5` | `9.96` (`root_height_collapse`) | `0.5956` | `0.7286` | `1904.2 / 1487.4` | `9.9084` |
| `exp10_m399` | `steady_1` | `10.00` | `1.0146` | `0.7270` | `1852.3 / 1837.1` | `9.7074` |
| `exp10_m399` | `steady_2` | `10.00` | `2.0932` | `0.7107` | `1827.7 / 1944.0` | `16.7973` |
