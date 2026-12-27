# 两个新工况的先导和信息隔离

AS-R39Z5 · [冻结条件](branch_test.md) · [原联合模型](branch_implementation.md) · [初标对账](branch_split.json) · [三种子输入](branch_visible.json) · [输入图](branch_input_graph.json)

## 已有证据

- [新模拟对象](../../tools/r39/branch_data39.py)的混合比例只在积分器内使用。取纯端点时，四种驱动、两条真实命令延续的状态、传感、网格统计和时间序列与 F 原内核逐值相同。新混合先导的 64 个父在历史上加密积分时刻，逐分量最大差 0.01923 mrad 和 0.01315 N·m 以内。最大值对应全部 168 拍的任一时刻。见[基准与加密](branch_plant.json)。
- 8 个新组和 64 先导父的标定输入与此前 228,704 份历史初标合并核对，共 232,864 份不同起点。在检查组内，同一父的两种作用仍共用标定与扰动。9 个组各自按 6101–6103 三个冻结 joint 生成历史提议。区别出现于合法运动证据后，不传入机理参数。输入图 20/20、28 条依赖、83 件，读取 413,085,836 字节复核。
- [预测先导](branch_forecast_pilot.json)覆盖 15 个方法。新网络这里仅试输入输出，未用于选择权重。每法 384 份切点与历史组合中有 282 份需要单独保留，另 102 份可在确认可见历史和全部输出逐值一致后按同一个内容索引存储。先展开核对再写入，复算时恢复原分母。切断未来实际八拍不改变第一切点。单独调用该条先验与整批中的原点计算最大分量差约 3.28×10⁻⁷。
- 混合先导中有 56 个非零父。两臂的实际量化历史相同数在共同、继续和换向处为 39、39、0。独立积分子步加倍，每个切点的 128 条物理历史中最优合格动作改变 0 次，任一候选合格改善最大变化 0.01472 mrad 以内。不能据此推断所有未见组的阈值稳定性。[评分先导](branch_score_pilot.json)另核对 165 个有效分组行和 498 组比较输入。

## 独立检查的顺序

[预报](../../tools/r39/branch_predict39.py) · [真实分支](../../tools/r39/branch_truth39.py) · [计分](../../tools/r39/branch_score39.py) · [任务依赖](../../tools/r39/branch_eval39.py)

先按 Z3 完成各先导、主干和 F 系列。新输入不需要读取正在训练的附加模型。正式的预报图等待 Z3 末轮与这里的输入图一起签收。先 45 个模型与种子作业，合并签收后才能生成真实后果。然后每组均有独立模拟和计分，最后汇总。静态检查 63 项、69 条依赖、452 件。

```bash
python -Bu tools/r39/branch_data39.py test
python -Bu tools/r39/branch_data39.py queue
python -Bu tools/r39/branch_data39.py queue --check
python -Bu tools/r39/branch_predict39.py pilot
python -Bu tools/r39/branch_truth39.py z_pilot
python -Bu tools/r39/branch_score39.py pilot
python -Bu tools/r39/branch_eval39.py test
python -Bu tools/r39/branch_eval39.py
python -Bu tools/r39/branch_eval39.py --check
```

本页没有比较尚未签收的新方法结果。纯二机理验证与混合错时检验不能合并报优势。下一项以同一状态在真实读入和屏蔽之间的行动差补测完整主动链条。
