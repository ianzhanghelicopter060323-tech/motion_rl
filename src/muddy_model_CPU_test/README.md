# E1 CPU 足泥模型测试与实验套件（`muddy_model_CPU_test`）

本目录实现 Chen 2026 足泥本构模型（竖直 D4-A 基线 + 限定直线往返水平模型 A/B 分支 + 3D 组合）的纯 CPU Python 数值验证与数据分析套件，不依赖 GPU / RL / Isaac。

## 文件结构

- `params.py`：Chen 2026 表 S1/S2（SI 单位，黏度列按 `MPa·s` 转 `Pa·s` 标注 `Corrected`）、平底足几何与显式未定假设（`Lc`, `Tr`, `nu`）。
- `core.py`：稳定指数更新器（对称负指数核 `K(a,b,h)` + 冻结中点吸附更新）、竖直 `VerticalD4AModel`、限定直线 `HorizontalLineModel`（显式拒绝转弯、越原点、退回后再压入、零方向与负深度）及 `CombinedMud3DModel`。
- `experiments.py`：一键运行 V、H1、H2、H3 全部实验并输出 CSV、PNG 图表与 `summary.json`。
- `test_muddy_cpu.py`：`pytest` 单元测试与回归测试（退化分母、静置松弛、长时稳态、两半步等价、瞬时吸力、边界与未闭合输入拒绝）。

## 运行命令（WSL Ubuntu-22.04）

```bash
cd /home/ian/motion_rl/src/muddy_model_CPU_test

# 1. 运行单元测试
python3 -m pytest -v test_muddy_cpu.py

# 2. 运行全部实验（默认输出到 /home/ian/motion_rl/runs/muddy_model_CPU_results）
python3 experiments.py

# 3. 另指定输出目录复跑（供独立验收）
python3 experiments.py --output-dir /tmp/muddy_e1_rerun

# 4. 使用独立备份的读图输入复跑（因 docs/ 在 .gitignore 中）
#    备份文件位于 /home/ian/motion_rl/runs/muddy_model_CPU_results/inputs/
#    （逐字节拷贝自 docs/patent/muddy_walk/1-env_model/e1-trajectory/{plate8,plateS3,flat9}.csv）
python3 experiments.py --data-dir /home/ian/motion_rl/runs/muddy_model_CPU_results/inputs --output-dir /tmp/muddy_e1_rerun
```
