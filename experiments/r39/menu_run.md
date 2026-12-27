# 相同候选预算的独立分组与执行接口

AS-R39M6 · [协议](menu_trial.md) · [初始历史](motion_roots.json) · [防重与初标队列](motionroots_graph.json)

[数据](../../tools/r39/menu_data39.py) 生成 20,480 个不同父。历史前 48 拍不重复计数由 329,504 到 349,984。原位置开发训练 8,192，控制检查 8,192，额外为弹性负载接合以后的研究保留 4,096。共 81/81 项。后者不会进入本试验的分母。

[机电预报](../../tools/r39/menu_predict39.py) 调用相同历史起点，每条偏置在自身模拟的上一回包上运行。主库与原库固定时钟和假设，去递归修正的固定系数对照也从同一个起点开始。只有在预报端可见的分支才有权改变模拟指令。[调试父](motion_predict_pilot.json)核对五组预报的任务方向、选项顺序、第一指令和原时相接口。原程序六字段三种子共 18 项最大差零。

[仿真后果](../../tools/r39/menu_execute39.py) 对四个库共有的反馈编号只执行一次。从各库 17 个编号合起来的 68 个位置共需 39 个不同配置。每种方法仍只能看自己那 17 案。验证回包来自各自的轨迹，同一低层律的作用才可共用。调试父中拿 4 个对每个库按原主机代码重新执行，[核对](motion_plant_pilot.json) 每步实发和回包完全相等，代价差最大 1.07 × 10⁻¹⁴ 以下。

[估价器](../../tools/r39/menu_learn39.py) 的 155 维输入包含原 152 项和三个反馈系数。训练父只保留估价实际使用的首、尾、平均及峰值出现时刻，不在数据盘另存全量训练轨迹。检查父保留完整数值以核对指定反馈策略的力矩和状态误差。原时相三项增益为零，删去这三列逐值还原原预报特征。[七种配置短程检查](motion_train_pilot.json)核对重复训练、反向以及末尾非整批推断。

```bash
set -e
python -B tools/r39/menu_data39.py queue
python -B tools/r39/menu_predict39.py pilot
python -B tools/r39/menu_predict39.py queue
python -B tools/r39/menu_execute39.py pilot
python -B tools/r39/menu_execute39.py queue teach
python -B tools/r39/menu_learn39.py pilot
python -B tools/r39/menu_learn39.py queue
```

采用与 [M4](menu_result.md) 同一受控环境。初始历史签收后预报与教学侧仿真可并行，均完成后估价器再启。每个 queue 追加 --check 核对。按 M5 锁定后才能计算新检查父的实际回包和后果。
