# M3.9 本机连续冲击/闭环与 RTX 4090 Isaac 单环境实测 (`motion-rl-m39-20261227-131429-8bb702`)

本目录新增 M3.9 独立模块（严格不修改任何历史源码、策略、本构参数、全局环境或历史运行数据）：

- `m39_local_cpu.py`：Part 1 本机 CPU 复核（沿用 M3.8 CPU 环境与原激励，`WB_ADAPT` 名义 `1.25 ms` 及 `h/2=0.625 ms`、`h/4=0.3125 ms` 在 `H1_guided_rig` 8.8 s 连续冲击与 `F_closed_loop` 2.0 s 闭环上，与相邻细档验证过的最细 `EX` 对照，严格执行每周期事件、沉陷/峰力/净冲量/末骨盆四门槛与零未收敛检查）。
- `m39_analysis.py`：`F_closed_loop_2s` 跌倒前/跌倒后分段离线后分析与统一汇总工具。
- `m39_isaac_force_verify.py`：Part 2A RTX 4090 真实 Isaac Lab G1 单环境同步外力施加与动力学核验（零力 vs 已知非零力、局部/全局坐标系等价性、COM 偏心扭矩、单步一次更新、同状态清零与全身 COM 线动量残余、PhysX 实际质量矩阵/Jacobian/转子惯量 `armature`/重力与科氏偏置/PD 驱动及限位假设核查）。
- `m39_isaac_closed_loop.py`：Part 2B RTX 4090 真实 Isaac Lab G1 单环境闭环实测（同初态、同策略 `Exp09 model_699.pt`、`seed=42`、`20 ms` 控制周期，`rigid` 本地无外网 PhysX 碰撞板、`mud_ex` 细步显式基准、以及严格在线的固定步长整机半隐式 `mud_wb_online`，记录峰值/冲量/沉陷/姿态/跌倒/实际步数及 CUDA 同步分项计时：物理、求解、调度）。
- `m39_tensor_4090_bench.py`：Part 2C RTX 4090 上直接调用 M3.8 批量张量求解器（43D Direct、16D Woodbury、6D Foot Rigid-Body）进行 `fp32/fp64` 精度、单环境异常隔离及 `B=1..4096` 吞吐/显存实测。
- `tests/test_m39.py`：M3.9 本地单元测试套件（变步长事件与冲量积分、足底 16 分区竖向 Jacobian 精确运动学、合力/力矩守恒、线性响应预测）。

## 复跑命令

### 1. M3.9 本地单元测试
```bash
cd /home/ian/motion_rl
PYTHONPATH=src /home/ian/.cache/m35-ace25f/bin/python -m unittest -v src/mud_GPU_env/tests/test_m39.py
```

### 2. Part 1 本机 CPU 连续冲击（H1 8.8 s）与闭环（F 2.0 s）
```bash
cd /home/ian/motion_rl
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/ian/.cache/m35-ace25f/bin/python -u -m mud_GPU_env.m39_local_cpu \
  --out-dir runs/g1_mud/m39_8bb702/r01/local_cpu --cases H1 F --f-duration 2.0
PYTHONPATH=src /home/ian/.cache/m35-ace25f/bin/python -m mud_GPU_env.m39_analysis \
  --f-dir runs/g1_mud/m39_8bb702/r01/local_cpu/f_closed_loop_2s
```

### 3. Part 2 RTX 4090 服务器实测（隔离 worktree 下通过 `lets_go.sh`）
```bash
# 张量求解精度、隔离与吞吐基准
bash lets_go.sh -- env PYTHONPATH=src python -u -m mud_GPU_env.m39_tensor_4090_bench \
  --out-dir runs/g1_mud/m39_8bb702/r01/tensor_4090 \
  --ref-pt runs/g1_mud/m39_8bb702/r01/tensor_4090/part_e_ref192.pt

# 同步外力与动力学核验
bash lets_go.sh -- env PYTHONPATH=src python -u -m mud_GPU_env.m39_isaac_force_verify \
  --checkpoint /root/autodl-tmp/motion_ws/runs/g1_joint_motion/seed42_20261213-025230/model_699.pt \
  --output-dir runs/g1_mud/m39_8bb702/r03/force_verify_v3 --physics-dt 0.000625 --seed 42

# 真实 G1 单环境闭环对照（mode 可选 rigid / mud_ex / mud_wb_online）
bash lets_go.sh -- env PYTHONPATH=src python -u -m mud_GPU_env.m39_isaac_closed_loop \
  --mode mud_wb_online \
  --checkpoint /root/autodl-tmp/motion_ws/runs/g1_joint_motion/seed42_20261213-025230/model_699.pt \
  --output-dir runs/g1_mud/m39_8bb702/r04/isaac_cl_0p4s/mud_wb_online_0p625ms \
  --physics-dt 0.000625 --duration 0.40 --speed 1.0 --seed 42
```
