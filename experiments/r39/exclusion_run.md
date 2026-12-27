# 同一条已发命令下的观察截止点检查

AS-R39R17 · [实验约定](exclusion_plan.md) · [训练与检查点](../../tools/r39/exclusion39.py) · [比例与逐记录计分](../../tools/r39/exclusion_score39.py) · [先导核验](exclude_pilot.json)

六种遮蔽都使用 50 个位置与 21 个输入分量，模型各 71,940 个参数。每一行有四个位置指令、四个命令差、四个关节实测位置、四个实测速度、四个位置跟踪误差和一个状态有效标记。标准化以后先遮住最后 H 行的实测量及跟踪误差，保留已发指令及其增量，窗口最早一行的增量置零。所有历史都重建自所在记录。输出预测同一行的四个内部电流，真实电流只在计算残差时读入。

先导逐档执行以下检查。改动当前窗口内应被遮蔽的全部状态和窗口之后的状态，输入保持不变。改动最后一个已知命令，输入必须变化。有可见状态时改动最后一个合法位置也必须变化。每种 H 在训练折测试第 3 步中断恢复至 8 步，检查损失、参数和 256 条预测逐值相同。H 为 50 时，同指令两份历史的预测差为零。这个结果只核对信息边界，不能推断接触力估计已经改善。

对 48 对与另 6 对动作分别核查 R12 固定的三个旧对照及切点数。训练图 45 个外折、种子与折内编号组合，每个连续训练 6 档。最后 1 个作业检查所有预测与权重、相同初始化、抽样与更新次数。计分图先用四个内折电流计算 54 项比例，再计整轴留出预测。阶段接续只依赖前段签收，不依赖对话。每 128 步保留一个可恢复位置。

在 [R12](free_result.md) 的受控环境中按顺序运行以下命令。

```bash
set -e
python -Bu tools/r39/exclusion39.py pilot
python -Bu tools/r39/exclusion_score39.py test
python -Bu tools/r39/exclusion39.py queue
python -Bu tools/r39/exclusion39.py queue --check
python -Bu tools/r39/exclusion_score39.py queue
python -Bu tools/r39/exclusion_score39.py queue --check
```
