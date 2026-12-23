# 固定 A 的具体探测以后，单独替换 B

[弱探测来源](p1r_weak.md) · [结果与负担](p1r_cross.json)

在已经看到主动选择效果后追加。每一行都在同一父、同一种子和同一个前置动作下，使用完全相同的已到报文、四个候选和 C 的约束。每个学习器按自己的模拟状态选择末段动作。对角线与原记录逐个核对。每根 512 个独立父，端到端的 26 拍 RMS 单位 mrad，越小越好。

|组|A 所用模型|纯物理 B|联合 B|GRU|去交互 B|
|---|---:|---:|---:|---:|---:|
|benign|joint|12.4150|12.3741|12.3677|12.3718|
|benign|physical|12.4129|12.3714|12.3647|12.3702|
|benign|gru|12.4124|12.3711|12.3650|12.3696|
|hard|joint|11.1570|10.9875|10.9836|10.9827|
|hard|physical|11.1541|10.9934|10.9838|10.9848|
|hard|gru|11.1465|10.9830|10.9720|10.9743|

后验诊断的 18 项单侧校正下界，正数支持联合 B。负担是相对所列对手的八项样本均值变化。此处固定探测，不能理解为各方法独立闭环。

|组|A 所用模型|对手|增益|下界|退步父|八项均值不升|
|---|---:|---:|---:|---:|---:|---:|
|benign|joint|physical|0.0409|0.0140|3|True|
|benign|joint|gru|-0.0065|-0.0150|16|False|
|benign|joint|nopair|-0.0023|-0.0065|6|False|
|benign|physical|physical|0.0415|0.0151|3|True|
|benign|physical|gru|-0.0066|-0.0147|16|False|
|benign|physical|nopair|-0.0012|-0.0045|6|False|
|benign|gru|physical|0.0413|0.0144|2|True|
|benign|gru|gru|-0.0061|-0.0138|13|False|
|benign|gru|nopair|-0.0015|-0.0055|4|False|
|hard|joint|physical|0.1695|0.0903|7|True|
|hard|joint|gru|-0.0039|-0.0393|24|False|
|hard|joint|nopair|-0.0048|-0.0211|20|False|
|hard|physical|physical|0.1608|0.0811|8|True|
|hard|physical|gru|-0.0095|-0.0471|25|False|
|hard|physical|nopair|-0.0086|-0.0290|18|False|
|hard|gru|physical|0.1635|0.0847|9|True|
|hard|gru|gru|-0.0109|-0.0482|25|False|
|hard|gru|nopair|-0.0087|-0.0291|19|False|
