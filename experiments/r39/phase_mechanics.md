# 先验、动作与实际后果的两次隔离

AS-R39AB10 · [事先标准](phase_trial.md) · [预报器](phase_prediction.md) · [仿真对象](../../tools/r39/phase_plant39.py) · [估价与回包读出](../../tools/r39/phase_learn39.py) · [两次决定](../../tools/r39/phase_policy39.py)

## 可推翻的检查

1. 将同一父的 8 拍准备末状态、末回包和上拍命令带入 20 拍闭环。真对象按自身程序积分，另一个代价实现逐条复算。4 个版本与 4 个出现条件各用 6 个已知调试父，每个父 476 条候选，共 45,696 次时间细分比较。每毫秒 4 次改成 8 次积分后，网格轴矩峰值的最大差为 0.002056 N·m，发出的逐拍指令浮点值有约 0.059% 改变。[数值检查](phase_plant_pilot.json) 说明过于接近零的负担变化可能对离散化敏感。保留原预定精度和门槛，另需以已锁决策复测。
2. 读出训练从相同的物理预报出发，七个准备动作和两种可能负载或时延都显式编码。每个真实访问只放自己的回包。扰动同父另一臂的回包，不得影响本臂的特征。14 种网络配置各用同一调试输入和同一种子训练两次各两轮，损失记录及权重逐项相同。[输入记录](phase_fit_pilot.json)
3. 旧后缀 0 和 1 恒等。新库只把“零准备、编号 0”相对本身的收益和风险固定为零。用专门构造的反例要求三个使用新库的版本都能选中编号 1。另以直接求和检查期望、撤掉信息检查主动项回到直接值、交换方向检查第一动作、逐条计算 1,792 个后验决定。最大求和差 6.67 × 10⁻¹⁶ 以下。[决策检查](phase_policy_pilot.json)

## 冻结路径

先完成 [AB9](phase_prediction.md)。以下命令顺序依赖成功签收，队列内可并行。每次 queue 加上 `--check` 可核对该阶段。中断后用相同的命令续跑，脚本或输入有变动需要另开版本。

```sh
set -e
python -B tools/r39/phase_plant39.py pilot
python -B tools/r39/phase_learn39.py pilot
python -B tools/r39/phase_policy39.py test
AS_PHASE_CPU=10 python -B tools/r39/phase_plant39.py queue learning
python -B tools/r39/phase_learn39.py queue
python -B tools/r39/phase_policy39.py queue first
AS_PHASE_CPU=13 python -B tools/r39/phase_plant39.py queue prefix
python -B tools/r39/phase_policy39.py queue second
AS_PHASE_CPU=13 python -B tools/r39/phase_plant39.py queue final
```

- 学习用 4,096 个父。标定用另 2,048 个父，只由准备回包计算各动作与机理对应的 8 档条件概率。继承 AB3 的平滑和阈值。
- 首次冻结保存每个选项的预期价值、主动与直接的前缀、无信息后缀和所有回包档下的应答表。只有在全部方案锁定才生成检查父的准备回包。
- 第二次冻结核对同回包同决定、晚变与不变的相同前缀及应答。全部通过才能启动真实仿真对象后缀。两次冻结不能避免训练先验与实际物理族不一致，该失配由四个出现条件分别暴露。

这是开发仿真的输入隔离和数值检查。训练签收和冻结后的检查成绩另报。
