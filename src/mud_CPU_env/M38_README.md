# M3.8 数值精度、降维与张量求解验证 (`motion-rl-m38-20261226-213918-ef62ad`)

本目录新增 M3.8 独立模块（严格不修改任何 M3.5/M3.6/M3.7/M3.7-R 旧源码、本构参数、策略权重或历史运行数据）：

- `m38_part_a.py`：Part A1（`H1_guided_rig` 8.8 s 柔和辅助台架补齐 `0.15625 ms` / `0.078125 ms` WB 与 EX，分周期核验与峰值/冲量分解）与 Part A2（`G_pullout_reentry` 三法 × 八档全部 24 条事件重导与统一判据）。
- `m38_part_b.py`：Part B（时间离散精度对照：纯阻尼解析阶与强阻尼反向振荡反例，严格区分理论二阶 `TRBDF2` 与实测一阶两段 `WB_CN_BE`；`B`/`G`/`F` 上对照 `EX`、`WB`、`WB_CN (θ=0.5)`、`WB_CN_BE` 与因果冲击自适应多速率 `WB_ADAPT`，采用精确变步长泥土历史采样间隔与变步长事件/冲量积分，并对所有 `WB*` 变体强制执行未收敛阻断）。
- `m38_part_c.py`：Part C（43 维直接 Cholesky → 16 维无除零 Woodbury → ≤6 维双足刚体物理精确分解与代数 SVD 6 维分解；跨形态/秩亏/离地/单双足/旋转 320 组实测精度与分段耗时）。
- `m38_part_d.py`：Part D1（`G 0.625 ms step 1262` 左踝限位及相邻/释放/无限位帧对照：原 WB、受约束克隆迭代 `WB_CSTR_CLONE`、局部活动集 KKT 投影 `WB_CSTR_PROJ` 与诊断极限关限位克隆）与 Part D2（`F`/`G` 上 `Picard_10` / `Picard_50` / `Anderson1_50`，固定容差 `1e-4 N`）。
- `m38_part_e_f.py`：Part E/F（CPU/CUDA 共用 PyTorch 批量张量求解器：43D Direct、16D Woodbury、≤6D Foot Rigid-Body；无逐环境 Python 循环，支持异构接触掩码、单环境失效隔离、局部重置、乱序索引；CPU `float64/float32` 跨条件数精度测评、CUDA `float32/float64` 对 CPU `float64` 精度与 GPU 异常隔离校验，以及 CPU 与本机 CUDA T600 批量吞吐/显存基准）。
- `m38_plots.py`：关键 SVG 图形生成脚本。
- `run_m38.py`：统一 CLI 复跑入口。
- `tests/test_m38.py`（位于 `src/mud_CPU_env/tests/test_m38.py`）：M3.8 单元测试与回归套件。

## 复跑命令

### 1. 单元测试（主基线 CPU 环境）
```bash
cd /home/ian/motion_rl
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/ian/.cache/m35-ace25f/bin/python -m unittest -v src/mud_CPU_env/tests/test_m38.py
```

### 2. R2 修订项复跑（Part B + Part E 参考生成 + 出图）
```bash
cd /home/ian/motion_rl
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/ian/.cache/m35-ace25f/bin/python -m mud_CPU_env.run_m38 \
  --parts B E PLOTS --device cpu --out-dir runs/g1_mud/m38_ef62ad/r02
```

### 3. 本机 CUDA 精度/隔离核验与基准（隔离环境 `~/.cache/m38-ef62ad/venv`）
```bash
cd /home/ian/motion_rl
PYTHONPATH=src \
  /home/ian/.cache/m38-ef62ad/venv/bin/python -m mud_CPU_env.run_m38 \
  --parts CUDA_CHECK F --device cuda --out-dir runs/g1_mud/m38_ef62ad/r02
```
