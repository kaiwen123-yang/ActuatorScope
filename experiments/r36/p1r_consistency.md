# 训练与推理条件，以及 C 交互训练的追加配对诊断

在主比较之外，用原先存下的同父误差重算。正增益代表对照减联合模型。前 27 项为 9 个主条件分别对比两端固定、只在推理更新、只在训练更新。每个根再看末拍差中差监督对比，共 35 个单侧同时下界，按 0.025/35 校正。每根独立父为 1,024 个，单位 mrad。C 行只比较动作差之差的预报误差，并不等同于实际动作选择改善。

|根|条件|对照|增益|下界|退步父|
|---|---:|---:|---:|---:|---:|
|normal|final|fixed|-0.0005|-0.0359|483|
|normal|final|test_only|0.0917|0.0335|424|
|normal|final|train_only|-0.0132|-0.0348|510|
|normal|C|nopair|0.0157|-0.0107|432|
|heavy|final|fixed|0.0324|-0.0025|465|
|heavy|final|test_only|0.1185|0.0768|373|
|heavy|final|train_only|0.0085|-0.0142|483|
|heavy|C|nopair|0.0576|0.0413|336|
|far|final|fixed|-0.0468|-0.0882|548|
|far|final|test_only|0.0788|0.0204|471|
|far|final|train_only|0.0072|-0.0110|344|
|far|C|nopair|0.0592|0.0383|369|
|up|early|fixed|0.0736|-0.1303|501|
|up|early|test_only|1.8189|1.4718|322|
|up|early|train_only|0.6272|0.4570|362|
|up|late|fixed|1.1234|0.9486|185|
|up|late|test_only|0.8597|0.7045|228|
|up|late|train_only|2.2326|2.0014|105|
|up|C|nopair|0.0337|0.0119|430|
|down|early|fixed|0.1323|-0.0488|445|
|down|early|test_only|3.2977|2.8167|264|
|down|early|train_only|1.8626|1.5921|219|
|down|late|fixed|0.5152|0.3810|303|
|down|late|test_only|5.0377|4.5633|42|
|down|late|train_only|3.8449|3.5283|44|
|down|C|nopair|0.1241|0.0948|310|
|rest24|preload|fixed|-0.2091|-0.2631|732|
|rest24|preload|test_only|0.2854|0.1894|398|
|rest24|preload|train_only|-0.1853|-0.2331|752|
|rest24|C|nopair|0.0684|0.0497|322|
|rest60|preload|fixed|-0.2553|-0.3195|819|
|rest60|preload|test_only|0.0574|0.0128|449|
|rest60|preload|train_only|-0.2709|-0.3198|895|
|rest60|C|nopair|0.0586|0.0367|340|
|exact|C|nopair|-0.0004|-0.0036|486|
