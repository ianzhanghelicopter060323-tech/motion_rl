# 项目运行约定

- 交付给用户运行的 Python 程序须提供 `script/` 下的 `.sh` 入口。由 Shell 脚本调用对应的 Python 实现。
- 面向用户的运行示例统一使用 `bash script/<入口>.sh`。按需由入口转发命令行参数，并保留 Python 进程的退出状态。
