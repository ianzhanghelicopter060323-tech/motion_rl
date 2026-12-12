# Unitree G1 平地训练归档

归档日期为 2026-12-12，时间按北京时间。保留今天已结束的分支和固定 PD 对照，并收录前一天的基线与首跑作为复现参照。仍在进行的全关节联合训练（`20261212-013334-104963`）留待训练结束后单独归档。

| 目录 | 内容 |
| --- | --- |
| [01-official-fixed-pd](01-official-fixed-pd/) | 官方固定 PD 基线，200 次更新，保存 `model_199.pt`、两档直行回放及服务器预检日志 |
| [02-lower-gain-first-3000](02-lower-gain-first-3000/) | 下肢联合零熵首跑，0–2999 轮，保留高台、续训起点和末轮 checkpoint，以及第 200、250、300、400、450 轮的回放 |
| [03-resume-from200](03-resume-from200/) | 第 200 轮起点的初次尝试与重跑。初次尝试记录到 221 轮。重跑记录到 498 轮，保留第 400、450 轮模型 |
| [04-resume-from250](04-resume-from250/) | 第 250 轮起点的单轮验证与正式续训。正式续训停止于第 449 轮，最新保存为 `model_400.pt` |
| [05-matched-fixed-pd](05-matched-fixed-pd/) | 匹配固定 PD 对照，日志记录到第 1487 轮。含第 500、550、600 轮的回放、同轮次的联合组对照和训练曲线 |
| [06-first-unitree-phase-gait](06-first-unitree-phase-gait/) | 首次引入 Unitree 风格的 AB 融合步态，随机初始化。最后完成第 723 轮，保留最佳回放第 200 轮以及退化与停训记录 |
| [07-unitree-phase-zero-progression](07-unitree-phase-zero-progression/) | Unitree 相位求和、8 cm 相对抬脚、落脚前移权重 0。第 500 轮两档走满，日志至第 625 轮 |
| [08-unitree-phase-fixed-2ms](08-unitree-phase-fixed-2ms/) | 固定 2.0 m/s 专项训练快照。最佳已评估模型为第 250 轮，事件记录至第 2390 轮 |

每份训练记录包含原始 TensorBoard 文件、逐轮 `training.csv`、`log-summary.json` 和实际生效的 `params/`，有独立控制台日志的运行也保留了该日志。归档的模型与其原有 `params/` 同级。训练摘要的持续退化窗口按各跑峰值之后的连续 20 轮统计，门槛为平均回报小于零、回合长度低于 100 步并且躯干触地终止率至少 95%。

[复现材料](00-reproducibility/) 包含服务器提交、驱动信息、Vulkan 配置和 Git 增量 bundle。bundle 需要基线提交 `9b1a25d`，导入前可用 `git bundle verify` 检查。[服务器来源清单](remote-sources.json) 记录直接复制文件的原始路径和 SHA-256。[本机校验清单](SHA256SUMS) 覆盖归档文件及派生汇总。

下一轮优先尝试步态约束。目标是让左右脚交替支撑和摆动，并让对侧手臂随步态相位摆动。沿用两档直行验收，同时记录触地顺序及肩关节相位，以便分开判断行走能力和步态外观。
