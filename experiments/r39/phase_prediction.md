# 先算可执行的反馈分支，后见真实回包

AS-R39AB9 · [协议](phase_trial.md) · [检查父](phase_intro.md) · [预报器](../../tools/r39/phase_predict39.py) · [清单](phase_prediction.json) · [置换试验](phase_predict_pilot.json) · [计算签收](phase_forecast_graph.json)

[之前的物理时钟修正](arrival_result.md)和[第一次联合控制器](preparation_result.md)沿用的历史接口相同。由当前 160 拍拟合状态，保持机电状态与循环隐向量连续。对于负载版本把负载惯量改为假设的 0.0059 或 0.01725 kg·m²，保留历史时延。时延版本保留估计惯量，只将基础输入时延设为 2 或 17 ms。两类都令额外外负载力矩项为零。此处是造出可证伪的预测分支，不得解释成已测准惯量、传输时延或外力。

从同一历史出发，七个准备动作各传播八次，两种解释各自生成预期回包。到此才分开两种未来任务和 17 套反馈轨迹，各次控制仍使用本路径上拍的反馈。整个 28 拍计入代价，不能只比较准备结束后的跟踪。首选阶段对两方向积分。每个父在每条路恰好有 476 个后果估计。

- 主方案 lead 同时预报 arrival、before、static 三种 B。其余三方案各用 arrival。nodiff 与 blindphysics 对照在后续读出阶段构造。
- D57 上 20 组 10,240 个父包含学习、标定和检查，六路 120 份预报，合计 29,245,440 条**模型候选**。21/21 任务，241 个签收输出，8,390,087,015 字节。数值后果由另一套仿真计算。
- 旧小样本 64 父逐路交换任务、机理和准备顺序，18 组种子与线路检查通过。local 与保留的原函数逐项相等，lead 与 local 在所有父上的同幅准备状态和预报完全一致。由此可把两者差别定位在后缀与新训练的读出上。两个版本的有效动作数相差一，仍需在归因时披露。

从 [AB8](phase_intro.md) 的已验输入继续运行

```sh
python -B tools/r39/phase_predict39.py pilot
python -B tools/r39/phase_predict39.py queue
python -B tools/r39/phase_predict39.py queue --check
```

检查父的真实后果仍未进入模型训练。锁定预报后，只给学习父生成完整真对象后果，校准父只生成准备阶段回包。
