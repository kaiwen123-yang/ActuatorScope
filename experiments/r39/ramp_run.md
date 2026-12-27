# 同一份首决定，四种过渡下重新产生实际命令

AS-R39N8 · [N7 登记](ramp_plan.md) · [积分核](../../tools/r39/ramp39.py) · [发令程序](../../tools/r39/ramp_run39.py) · [按父和旧尾部计分](../../tools/r39/ramp_score39.py) · [首决定锁](ramp_first.json)

## 核对过的内容

- [数值核对](ramp_numeric.json)在两个未来突变组、四程序中各取 48 条和一条旧极值位置，共 32 个组与过渡组合。零过渡时，重播原已发命令的状态、观测、子步网格与原核逐值相同。用原偏置在新对象重做低层反馈时，零过渡复现原命令和代价。三个连续时长共 552 个有效切换位置，变化边界包含旧的传动扭矩值。固定命令把 RK4 步长由 0.25 ms 减半，最大网格轴矩峰值差 0.00790 N·m 以内，电流 0.00108 A 以内，角度 0.00589 mrad 以内。这些是所测位置的差异，未用作统一误差界。
- [闭环先导](ramp_loop_pilot.json)在 loop6 的抖动驱动、0 号扰动、1,024 条臂路径上运行四条基础策略和 dev。先核对实际动作承诺，再从首个时刻用最终偏置重放各路径，检查命令、拍内峰值和全程代价。额外把这个程序的八次扰动在零时长下全部重算，核对原 strict15 及 review40。
- 首次选择预演时，沿用了只在 CPU 读出阶段启用的确定性选项，导致尚在进行的 CUDA 矩阵运算报错。将其限定在历史 GPU 预演完成后的 CPU 打分阶段，并从新进程重跑先导、首选择和八次重演。没有更改权重和阈值。
- 初始记录的全部可见字段在两臂相同，按父指派同一个种子。跨两组及四个程序，压力法与只用本地法在 8,192 个臂位置分别提前选择 2,386 和 2,290 次。未来的噪声编号和传动过渡时长不进首选。两条策略均索引四条实际运行轨迹中的一条。独立检查了全部六种记录字段的索引。

## 从干净目录复算

先按 [N4](coupling_result.md) 和 [Q3](early_result.md) 复现重复动作、主干和冻结读出。完整执行图 36 项，首决定锁之后才按组、驱动、时长执行。计分图另 1 项。控制阶段每种方法均在原四个切点重新看本案的实收数据。末尾计分检查与旧 88 条严重位置的配对。下面按实际依赖执行，进入各阶段无需对话持续在线。

```bash
set -e
python -Bu tools/r39/ramp39.py
python -Bu tools/r39/ramp_run39.py pilot
python -Bu tools/r39/ramp_run39.py queue
python -Bu tools/r39/ramp_run39.py queue --check
python -Bu tools/r39/ramp_score39.py test
python -Bu tools/r39/ramp_score39.py queue
python -Bu tools/r39/ramp_score39.py queue --check
```

另做的先导重演可以在正式图前按顺序运行 ramp_run39.py 的 `propose loop2`、`propose loop6`、`seal`、`roll loop6 3 0`。只在没有同名正式作业时执行。本页只登记接口和数值复核。
