# G1 首次引入 Unitree 风格双足相位

2026-12-12 在 AutoDL RTX 4090 运行。AB 融合组从随机初始化开始，种子 42，2048 个并行环境，计划 3000 次 PPO 更新。训练结合 Unitree 风格的 0.8 s 相位时钟、左右半周期错开与接触匹配，并加入落脚领先和摆动脚高度。支撑脚防滑沿用 G1 平地任务。训练代码提交为 `6b9d4ab`。[Unitree G1 相位与接触实现](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_env.py)

**本轮结果仍不理想。** 训练总回报第 510 轮达到 31.10。第 547–566 轮满足归档的持续退化标准。第 723 轮是最后完成的更新，随后 PPO 更新前概率比一致性检查触发，最大偏差 0.03294 超过 0.03 限值。最后保存的模型为 `model_700.pt`，尚未纳入双档回放。完整日志保留了错误诊断和触发前后的训练指标。

已回放第 200、250、300、350、400、450、500、550、600 轮。两档各用 32 个环境、种子 42、固定前进指令 0.5 和 1.0 m/s，最多 20 s。第 200 轮两档均 32/32 完成，前向 RMSE 为 0.0632 / 0.1263 m/s，两档平均误差最低。第 250 轮与它接近。第 550、600 轮在两档均为 0/32 完成。

第 200 轮两段单环境渲染从第 2 秒起均未观察到双脚前后顺序反转。第 450 轮在 0.5 m/s 的落脚领先比例为 94.2%，有效支撑转换中的左右换脚率为 0.75%。当前落脚奖励会给同一只脚重复领先计分，因此应把脚是否从后方越到前方与完成率、速度误差分开记录。

- [逐轮训练指标](training.csv) · [训练曲线](training-comparison.png) · [停止与退化摘要](log-summary.json)
- [双档回放指标](evaluation/comparison/AB-checkpoint-metrics.csv) · [足部前后位置对照](evaluation/comparison/AB-foot-order.png) · [论文与 Go2 参照](evaluation/comparison/paper-go2-reference.csv)
- [第 200 轮 0.5 m/s](videos/AB-200-0.5ms.mp4) · [第 200 轮 1.0 m/s](videos/AB-200-1.0ms.mp4) · [第 600 轮跌倒慢放](videos/AB-600-fall-slow-motion.mp4)
