# 把前后两次估价接进同一条控制路径

AS-R39E10 · [冻结方法](elastic_value_plan.md) · [学习代码](../../tools/r39/elastic_learn39.py) · [控制规则](../../tools/r39/elastic_policy39.py) · [计分](../../tools/r39/elastic_score39.py)

## 从状态到动作

每项估价输入 136 维。历史与已知信息为末六拍、初始状态、目标选项、准备与后缀、假设的接合前后刚度、当前切点共 106 项。其余 30 项为条件快状态 8 项、机电分支预测 11 项和相对原零准备零偏置预测的 11 项差值。实际比较基准未执行，不能把另一条准备的真实回包借到本路径。七种准备、两个目标方向、五个未来、17 个后缀都保留。每个样本在训练时同时取修订前和修订后的估价，后一项只在该真实分支自己能收到的回包上监督。

网络两层分别为 128、96。按 5 mrad 缩放四个连续目标，另外四项用概率交叉熵。对相同历史和方向，先对后缀减同一准备的第零案，再对五个机理的差计算方差。后一项等价于全部有序机理对平方差均值的一半。nodiff 去掉后一项。blind 保留历史初值、任务、假设与同一回包通道，不使用候选物理预报。

[训练先导](elastic_value_pilot.json) · [曲线](elastic_value_curves.csv) · [权重锁](elastic_values.json) · [训练图](elasticvalue_graph.json)。四种估价器各三个种子、4,096 个父、每批 16 父、16 轮，共 49,152 步。5/5 项任务。核对动作干预轴、监督行与真实可读回包、平均物理特征版本、相同起点、批序和末轮恢复。

## 第一决定已经否决一项主判

[每组首选](elastic_first_choices.csv) · [第一次冻结](elastic_first.json) · [实际准备回包锁](elastic_received.json)。新检查父 4,096 个，主动选非零准备 2,968 个，直接 2,872 个。二者选不同准备 272 个，**6.64%，未超过预定的 10%**。拿掉后继不可行罚项，非零数变为 3,438。只优化角度时为 1,562。非零数和专门为信息改变动作是两种计数。上述任一行为数字都不能说明新增动作带来了正的控制收益。

[两阶段小样本](elastic_policy_pilot.json) 对立刻读包的条件积分与逐项求和差小于 3.34 × 10⁻¹⁶，无信息时两种值退回一致。执行原小样本 64 个父的 17 种路径，分别按三个可观察分支和两方向生成后缀，不给决策器访问载荷标签。[计分小样本](elastic_score_pilot.json) 对七个量、四个分组、17 个路径与 64 个父共 30,464 项手动分组等价性核对为零差。[首次决定图](elasticfirst_graph.json) 9/9，[真实准备图](elasticprefix_graph.json) 17/17。保留主方法，按原协议继续，不因触发不足而更改重要性门槛。

```bash
set -e
python -B tools/r39/elastic_learn39.py pilot
python -B tools/r39/elastic_learn39.py queue
python -B tools/r39/elastic_policy39.py pilot
python -B tools/r39/elastic_score39.py pilot
python -B tools/r39/elastic_policy39.py queue first
python -B tools/r39/elastic_truth39.py queue prefix
python -B tools/r39/elastic_revise39.py queue checked
python -B tools/r39/elastic_policy39.py queue second
python -B tools/r39/elastic_truth39.py queue final
python -B tools/r39/elastic_score39.py queue
```

每个 queue 追加 --check 核对签收，调试评分在正式检查后果之前独立运行。后续实得收益与预报变化必须另报。
