# G1 泥地五阶段实验 · E3a 服务器逐脚采力入口交付与批次 ① 勘误报告

- **任务号**：`motion-rl-e1-e5-20261223-185204-d912`（E3a 服务器启动前返修完成版，已按 `revision_collect2` 完成全部 4 项修复）
- **新增代码与入口**：
  - 核心采集程序：`/home/ian/motion_rl/src/muddy_model_CPU_test/e3a_collector/collect_g1_loads.py`
  - 离线快速校验器：`/home/ian/motion_rl/src/muddy_model_CPU_test/e3a_collector/validate_g1_loads.py`
  - 本地离线单元测试：`/home/ian/motion_rl/src/muddy_model_CPU_test/e3a_collector/test_g1_load_collector.py`
  - 服务器 Shell 入口：`/home/ian/motion_rl/script/collect_g1_mud_loads.sh`

---

## 1. E3a 可移植 Isaac Lab 物理子步采力实现说明

### 1.1 复用链路与工程隔离
- 复用 `script/gain_run.py`（`restore_configs`, `launch`, `save_json`）、`script/g1_baseline.py`（`configure_forward_replay`, `make_env`）与 `go2_gain.learning.GainRunner`；
- `script/collect_g1_mud_loads.sh` 自动将 `src`、`script`、`e3a_collector` 注入 `PYTHONPATH`，可直接通过 `bash lets_go.sh -- bash script/collect_g1_mud_loads.sh ...` 启动；
- 单次启动 `AppLauncher` 后**显式 `import isaaclab_tasks`** 完成 gym 任务注册，顺序执行多档速度（默认 `0.5 / 1.0 / 2.0 m/s`，每档默认 `4` 环境、`seed=42`、`8.0 s`，支持 `--smoke` 2 env / 2 s 冒烟），**自第二档速度起调用 `create_new_stage()`** 清理上次残留 stage，每档结束后 `collector.uninstall()` 并 `env.close()`。

### 1.2 物理子步采样与关键防错设计
1. **严格在 `scene.update(dt)` 后、`reset` 前采样**：
   - 核对 `/home/ian/IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py`（L183–222）：`decimation` 循环内每次 `sim.step()` 后调用 `scene.update(dt=self.physics_dt)`，循环结束后才执行 `termination_manager` 与 `_reset_idx()`。
   - `SubstepForceCollector` 包装 `env.unwrapped.scene.update`：仅在 `begin_control_step()` 后且 `_substep_in_control < decimation` 时捕获；**采满 `decimation` 次立即关闭录制开关**，彻底免疫 `env.step()` 内部 `_reset_idx()` 额外触发的 `scene.update()`；并在 `end_control_step()` 中严格校验 `n_captured == decimation` 采齐。
2. **明确隔离 `sensor.body_names` 与 `robot.body_names` 下标**：
   - `resolve_body_and_sensor_indices()` 分别在 `sensor.body_names` 和 `robot.body_names` 中按名查找 `left_ankle_roll_link` / `right_ankle_roll_link`，并单列 `other_sensor_ids`（记录 `other_net_force_w` 与 `other_force_max_norm`）；
   - 自动检查 `cfg.scene.contact_forces.update_period`：若大于 `physics_dt` 则置 `0.0` 确保每物理子步刷新，并在元数据中记录实际刷新周期。
3. **独立全身质量加权 COM 与四元数约定**：
   - 使用 `robot.data.default_mass` 与 `body_com_pos_w` / `body_com_lin_vel_w` 计算独立于足力的全身质量加权 COM 位置与速度（并附后向差分 `com_acc_fd_w`）；
   - 显式记录 `quat_convention = "wxyz_isaaclab (PhysX internal xyzw converted by IsaacLab)"`，并提供 `quat_xyzw_to_wxyz` / `quat_wxyz_to_xyzw` 辅助转换。
4. **完整保存字段与离线校验**：
   - 原始 `.npz` 保存：`time_s, dt_s, control_step, substep_idx, foot_forces_w, other_net_force_w, other_force_max_norm, com_pos_w, com_vel_w, com_acc_fd_w, total_mass_kg, foot_pos_w, foot_quat_wxyz, foot_lin_vel_w, foot_ang_vel_w, root_pos_w, root_quat_wxyz, root_lin_vel_w, root_ang_vel_w, joint_pos, joint_vel, action, command, valid, terminated, time_out`；
   - 元数据 `_meta.json` 保存：`cfg.sim.gravity` 真实重力向量、关节名顺序、刚体名顺序、传感器刚体名顺序、每刚体质量与总质量、USD 路径、checkpoint SHA256、足底几何依据与跌倒计数；
   - `validate_g1_loads.py` 自动校验：字段/形状对齐、非有限值、传感器刷新周期下采样告警、自动重置后 `valid` 掩码单调性、四元数单位模；**竖直主残差改用相邻速度后向差分** $r_{\text{bwd},z}[t] = F_{\text{tot},z}[t] - M[t](g + (v_{\text{com},z}[t] - v_{\text{com},z}[t-1])/\Delta t)$ 以精确匹配 PhysX 本子步冲量，中心差分残差另列为 `newton_z_central_residual_rms_N`。

### 1.3 服务器运行命令（待 Codex 审核通过后由服务器执行）

```bash
# 1. 短冒烟测试（0.5 m/s, 2 envs, 2.0 s）
bash lets_go.sh -- bash script/collect_g1_mud_loads.sh \
  --checkpoint runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt \
  --output-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/smoke_exp09 \
  --smoke --seed 42

# 2. 实验 09 model_699.pt 正式采力（0.5 / 1.0 / 2.0 m/s, 4 envs, 8.0 s）
bash lets_go.sh -- bash script/collect_g1_mud_loads.sh \
  --checkpoint runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt \
  --output-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp09_m699 \
  --speeds 0.5 1.0 2.0 --num-envs 4 --duration 8.0 --seed 42

# 3. 实验 10 model_399.pt 正式采力（0.5 / 1.0 / 2.0 m/s, 4 envs, 8.0 s）
bash lets_go.sh -- bash script/collect_g1_mud_loads.sh \
  --checkpoint runs/archive/g1/10-g1-gait-refinement/seed42_20261213-212640/model_399.pt \
  --output-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp10_m399 \
  --speeds 0.5 1.0 2.0 --num-envs 4 --duration 8.0 --seed 42

# 4. 独立离线校验单个场景
python3 src/muddy_model_CPU_test/e3a_collector/validate_g1_loads.py \
  <output_dir>/steady_1.npz <output_dir>/steady_1_meta.json
```

### 1.4 本地离线自测结果
- `bash -n script/collect_g1_mud_loads.sh` & `python3 -m py_compile`：通过；
- `python3 -m pytest -v src/muddy_model_CPU_test/e3a_collector/test_g1_load_collector.py`：**7/7 PASSED（0.07 s）**：
  1. `test_body_and_sensor_index_separation`（错位下标严格隔离）
  2. `test_quat_convention_roundtrip`（PhysX `xyzw` ↔ IsaacLab `wxyz`）
  3. `test_mass_weighted_com_independent_of_root`（全身质心独立于根位置）
  4. `test_substep_collector_reset_isolation_and_newton_validation`（非恒力半隐式欧拉、模拟 `env.step()` 内部 `_reset_idx` 触发的额外 `scene.update` 被精确屏蔽、后向差分主残差 `< 1e-6 N`、中心差分另列）
  5. `test_decimation_under_capture_raises`（未采齐 `decimation` 次时显式报错）
  6. `test_validator_catches_nonfinite_and_invalid_reset_mask`（检出 NaN、非单调 `valid` 与传感器下采样告警）
  7. `test_cli_smoke_flag`

---

## 2. 批次 ① 报告勘误更正（按 `revision_e3a` 审核意见逐项更正）

1. **拒绝原 `.npz` 路线 A**：原归档 `.npz` 存在 14 字段与 17 字段不同版本，必须严格按实际权重对应，且 `root_z` 仅为骨盆根高度而非全身质量加权质心（亦无逐脚接触力），故**撤回批次 ① 路线 A 建议**，改以本 E3a 服务器原 Isaac Lab 物理子步采力为唯一正式载荷来源。
2. **Fig. S12(b) 论文绿线释放时刻更正**：论文模型绿线最后一次低于 `-1 kPa` 噪声带的时刻为 **`8.74 s`**（原表误写为 `~8.42 s`；实测黑线为 `8.42 s`）。
3. **Fig. S12(b) 负冲量差异归因更正**：实测黑线（`6.864 kPa·s`）与本端 D4-A（`2.414 kPa·s`）总差 `4.450 kPa·s`，其中 `8.02 s` 几何离泥后的尾段仅占约 `3.0 kPa·s`，其余约 `1.45 kPa·s` 来自 `7.42–8.02 s` 接触内拔出段波形与峰值相位差异，**并非全部由几何硬截断导致**。
4. **读图推断假设声明**：Fig. S12(b) 中由 Linear 红线反推的运动时序节点、该图对应 $W=25\%$ 的参数匹配关系以及离泥后尾段的颈缩归因均属于**读图推断假设**，不构成对原实验输入的精准验证；E2 结论维持 **`证据不足`**。
