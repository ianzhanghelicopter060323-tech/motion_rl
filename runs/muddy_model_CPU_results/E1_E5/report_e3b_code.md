# E3b 单足自由垂向沉陷代码与单元测试交付报告（项目副本）

详见主交接报告：`/home/ian/whisper_ws/handoff/docs/report_e3b_code_motion-rl-e1-e5-20261223-185204-d912.md`。
- 测试结果：`python3 -m pytest -v src/muddy_model_CPU_test/e3b_bearing/test_e3b_bearing.py` -> `6 passed in 1.15s`。
- 入口脚本：`bash script/run_e3b_bearing.sh`（等待 `E3a_server_loads/{exp09_m699,exp10_m399}/manifest.json` 齐全后执行正式分析）。
