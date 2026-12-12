# Go2 平地训练归档

这份档案保存在本机 `runs/archive/go2/`。按开发阶段保留模型、配置、回放和逐轮指标。同名模型属于不同运行目录，按下表区分。每份 checkpoint 与训练时的 `params/` 保存在同一目录。

| 阶段 | 目录 | 保留的关键证据 |
|---|---|---|
| 12 月 8 日 · 环境与固定 PD | [01-fixed-pd](01-fixed-pd/) | 64 环境短测的 `model_1.pt`、启动记录，2048 环境吞吐基准的 `model_119.pt`、本机原始日志和分析图 |
| 12 月 9 日 · 联合训练设计 | [docs](docs/) | 设计对照、算法笔记、开发记录、初期回放视频 |
| 12 月 10 日 · 首轮联合训练与故障复现 | [02-first-joint-training](02-first-joint-training/) | 首轮 `model_600.pt` 和 `model_750.pt`、退化的 `model_1200.pt`、实际续训用的 `model_881.pt`、双速度回放及概率比诊断 |
| 12 月 10 日 · 动作变化惩罚 | [03-action-rate-ablation](03-action-rate-ablation/) | raw/effective 各自的 `model_1000.pt`、配置与完整逐轮指标，另附正熵系数 0.01 的 effective 续训日志摘要 |
| 12 月 10 日 · 上一动作观测 | [04-previous-action-observation](04-previous-action-observation/) | 原始和实际执行观测的两份逐轮记录，以及后者的 `model_550.pt` 和回放 |
| 12 月 10 日 · 增益限速 | [05-gain-rate-ablation](05-gain-rate-ablation/) | capped 的 `model_600.pt`、`model_1550.pt`，uncapped 的 `model_700.pt`，逐轮指标及对应回放 |
| 12 月 10–11 日 · 熵对照 | [06-entropy-ablation](06-entropy-ablation/) | 零熵的 `model_650.pt` 和 `model_2550.pt`，小熵的 `model_700.pt`，两组逐轮指标及候选回放 |

## 续训起点

- 首轮联合训练的 `model_750.pt` 用于 raw/effective 奖励对照，也用于排查第 772 轮后训练退出。诊断续训生成 `model_881.pt`，之后的退化回放使用其下游的 `model_1200.pt`。
- 实际执行观测组的 `model_550.pt` 是 capped/uncapped 的共同起点。后续零熵和小熵都从 capped 组的 `model_600.pt` 出发。
- 各次运行的原始恢复路径、参数和软件版本保存在 `run.json`。固定 PD 使用 Isaac Lab 自带 Go2 任务，其配置格式为 YAML。

## 日志和复现

- `training.csv` 对训练日志逐轮提取指标。启动阶段尚未输出的字段留空，完整回合数和结束轮次可从 `log-summary.json` 核对。原始日志片段保留启动、峰值、谷底、峰值后首次负回报附近和末轮。
- 回放目录保留速度、力矩和功率汇总、逐环境回合数据、代表关节时序以及环境配置。两档评估分别为 1.0 和 2.0 m/s。
- [复现材料](00-reproducibility/) 包含 Git bundle、提交历史、归档时核对的服务器仓库 HEAD 及 Vulkan 配置。各阶段的原始环境记录和启动信息见[开发记录](docs/开发记录.md)。
- [服务器来源清单](remote-sources.json) 记录每个远端文件的原始路径、转换方式和 SHA-256。[本机校验清单](SHA256SUMS) 覆盖已归档的所有产物。
