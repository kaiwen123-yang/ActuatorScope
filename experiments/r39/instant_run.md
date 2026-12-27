# 历史窗口和隐藏标签的接口复核

AS-R39W4 · [W3 比较约定](instant_plan.md) · [逐分片支持](instant_inputs.json) · [输入签收](instant_input_graph.json) · [训练先导](instant_pilot.json)

**四十个片均从可见的 100 行重构。** 取角度分度和电流分度还原整数读数，按各自允许的时钟重算分段线性投影。训练和开发共 204,800 个时刻与视图组合，819,200 个窗口。最早的有效读数距查询 52 ms，投影与 W1 的差全部通过绝对容差 2×10⁻⁹ 检查。第一行的差分速度和第 96 ms 投影分别换成无效值，预报不变。时钟外各视图的年龄占位仍为 2 ms，程序不能按真实源时间插值。

**特征可以逐项替换。** 令 $c=K[i]_\phi$，$v=[\dot a]_\phi$，$r=J[\ddot a]_\phi$。terms 给 $c,v,r$，weak 给 $c,v,c-r-bv$。固定标尺下最后一个分量和 $r$ 互相可还原。每种读出另有起止与采样计数、最新角度电流、收包间隔和角度跟踪残差。blind 同时置零所有可见电流及电流和轴矩原点。project 使用训练标签 $[\tau_s]_\phi,[f]_\phi$，部署特征和 weak 逐值一致。附加损失按 1 和 0.1 N·m 分别归一。ridge 使用 raw 的 100 行、五个即时量，训练均值与标准差缩放，每样本平均的岭系数 10⁻⁴，截距不惩罚。

六种 GRU 均含 30,220 个名义参数。5,120 行训练先导做 10 个更新，同种子重复参数逐值一致，换序后的预报最大差零。project 在同样本排列下因辅助目标更新不同。冻结模型时检查每轮排列和实际更新数，推理只读 dev 可见片。预测全体签收后才由独立评分脚本读开发标签。此前 W2 已看过旧开发标签的事实不变。

## 干净环境复算顺序

先按 [W2](balance_result.md) 重建并核对 40 个片和原清单。在同一受控运行目录执行以下命令。长任务可由 tmux 一次顺序执行，图内拟合最多五个 GPU 作业和两个 CPU 作业并发。队列只因资源不足等待，不设完成时间。

```bash
set -e
python -Bu tools/r39/instant_data39.py test
python -Bu tools/r39/instant_data39.py queue
python -Bu tools/r39/instant_data39.py queue --check
python -Bu tools/r39/instant_queue39.py test
python -Bu tools/r39/instant_queue39.py
python -Bu tools/r39/instant_queue39.py --check
python -Bu tools/r39/instant_score39.py queue
python -Bu tools/r39/instant_score39.py queue --check
```

[历史权限](../../tools/r39/instant_data39.py) · [训练与预测](../../tools/r39/instant_fit39.py) · [任务图](../../tools/r39/instant_queue39.py) · [按父计分](../../tools/r39/instant_score39.py)。训练及预测图为 43 项、80 条依赖、104 件。完整结果需看评分图。本项没有用设备、封存或未来控制信息。
