# 新根的隔离、可见历史和候选预测

AS-R39I5 · [I4 假设和分组](arrival_test.md) · [逐组清单](arrival_roots.csv) · [冷启动核验](arrival_split.json) · [预测先导](arrival_forecast_pilot.json) · [数据程序](../../tools/r39/arrival_data39.py) · [预报程序](../../tools/r39/arrival_predict39.py)

1. 41 组独立起点，计入每个检查父的六种重复条件后共 81 个分片。首 48 拍命令和回包的完整组合，与原库 263,776 个起点以及同批其他独立父没有重复。本次新增 20,544 个，累计核对 284,320 个。这个数是历史登记范围，不能按独立设备数或未见检验分母引用。
2. 每个检查父在六条件下的前 148 拍实收回包、全部已定指令、参考、测量扰动和附加作用幅值逐值相同。其余只允许改变登记的机理比例、出现时刻及入令时延。用零作用控制核对两臂一致。条件改变后同一个父仍用原指派种子。独立拟合只读训练资料。查询 B 时只传入真实的命令、回包、目标、合法标定所得量和已到历史的模型特征。物理对象参数只交给模拟与评分。
3. 先导 64 父有 192 个成对切点，113 对同史。15 种方法均通过同史输出相同、前缀和预测接口回归。新八法在先导使用初始参数，额外检查候选换序和固定命令重放。先导里选了多少次不能代表训练后覆盖。
4. 保留各案的负载、轴矩、电流与解释质量，另存相对代价、各条件下首次改令时刻、峰值时刻和相对旧峰值的余量。按解释质量作均值和标准差，共 36 个分量。仍用原来 17 个反馈候选和 Z 的主判选案。新分量供后续 C 另作对照，未进入原选案。未来每个控制项须分别锁定后再交付模拟后果。
5. 历史图 124 项。四个预报图按学习、选、查、验的顺序分别为 61、31、31、181 项。末轮与历史两条前置路径均通过后才允许正式预报。全部为开发模拟。此页只验收已生成的历史分组和先导，不预填其他结果。

## 复算顺序

准备 [I3](arrival_train.md) 的末轮与 [Q2](early_run.md) 的历史清单。前两行可与新权重训练并行。其余命令等待前置签收。脚本会核查本机的受控目录，逐段以成功返回为接续条件。

```bash
set -e
python -Bu tools/r39/arrival_data39.py queue
python -Bu tools/r39/arrival_data39.py queue --check
python -Bu tools/r39/arrival_predict39.py test
python -Bu tools/r39/arrival_predict39.py pilot
for partition in fit tune review exam
do
  python -Bu tools/r39/arrival_predict39.py queue "$partition"
  python -Bu tools/r39/arrival_predict39.py queue "$partition" --check
done
```

审计入口是生成的每个分片签名、选用的版本和独立预测锁。原始帧、模型及成对的隐藏输入均留在受控环境。
