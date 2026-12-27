# 用原来没有通过的那一组做版本回归

AS-R39K6 · [K5 一次性复验](repeat_plan.md) · [冻结版本核对](repeat_pilot.json) · [数值先导](repeat_truth_pilot.json) · [新根分配](repeat_roots.json) · [历史锁](repeat_inputs.json) · [输入图](repeat_input_graph.json)

## 先回答是不是同一个控制器

用 K4 的 at_exam7_onset 做回归。这组有 512 个独立父、两臂、共同与同向及换向三个切点。新程序每父仍选择旧函数指派的一个种子，沿用原来的分批顺序。15 个 B 的全部预报字段、19 种学习打分的四个决策分量、20 种方法的 61,440 个组内切点与臂选择均逐值一致。分数门槛按冻结文件读入，断言全为 0.20。旧组没有进入新父的检验分母。

额外 64 父先导验证了预报转为实际切点、17 案的双精度重演和计分。21 种选择包括只作参考的 signed。先导实际 56 个非零父和 8 个零作用父。独立成本算法的最大差小于 7.2×10⁻¹⁵。只保留换向后 20 拍后果的必要输入，三切点的既有顺序与训练后控制完全一样。

## 输入和时序

在 I5 冷启动签名之后增加 16,448 个含先导的新起点，累计核对 300,768 个。32 个正式根与 6 个条件生成 192 个正式片，先导单列。每一父从一份已发命令和实收历史推断，对应条件共用初始状态和噪声。输入图 68 项、132 条依赖、967 件已签收。所有打分和选择先锁，才产生检查后果。

预报的模型均值负载、轴矩与当前切点量保留到计分，完整分支可用同一权重和输入重建。候选实际模拟后只留紧凑的逐父与负担结果。控制以 16,384 个全体父为分母，预报的描述量用 14,336 个非零父。预测轨迹的采样峰值和真实 0.25 ms 网格峰值分开处理。

## 干净复算

在 [K4](decision_result.md) 与 [I7](arrival_exam.md) 完成的 RUN 中开始。按下面的顺序运行。第一段在先导通过后最多六个 CPU 与三个 GPU 作业并行。第二段五个 GPU 作业分别分配不同的根。第三段统一动作锁后最多七个 CPU 作业。

```bash
set -e
python -Bu tools/r39/repeat_data39.py pilot
python -Bu tools/r39/repeat_data39.py queue
python -Bu tools/r39/repeat_data39.py queue --check
python -Bu tools/r39/repeat_decide39.py fixture
python -Bu tools/r39/repeat_score39.py test
python -Bu tools/r39/repeat_decide39.py queue
python -Bu tools/r39/repeat_decide39.py queue --check
python -Bu tools/r39/repeat_score39.py queue
python -Bu tools/r39/repeat_score39.py queue --check
```

[新根](../../tools/r39/repeat_data39.py) · [冻结决策](../../tools/r39/repeat_decide39.py) · [真实核验](../../tools/r39/repeat_score39.py)。该复验与原 K4 分开登记，本页没有写入新检验成绩。
