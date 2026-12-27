# 单电机程序怎样从一条历史发出一条命令

AS-R39S5 · [接口和计时约定](runtime_plan.md) · [模型与训练](preparation_fitted.md) · [CPU 机电实现](../../tools/r39/host_motor39.py) · [状态机](../../tools/r39/controller39.py) · [单实例重放](../../tools/r39/controller_check39.py) · [GPU 图](../../tools/r39/captured39.py)

这是可执行的单轴模拟研究接口。它处理一条轨迹的合法反馈，不需要传入同一机械父的另一臂，也不向实物或控制总线发令。完整性检查使用受控目录的标定和训练权重。没有发布真实电机部署包。

## 按先后调用

- 由 Bundle 读取一份已签收的 joint 和分段或整拍时钟网络、三份候选读出、三份分数读出以及观察概率表。种子是预先指派的启动条件。固定两个代表惯量和无额外外力的假设只适用于本任务。
- 用 156 条已经发生的命令、角度速度电流报文和前 48 拍合法标定结果建立 SingleMotor。调用 begin 追加四拍，提供对称的正负两个可能目标。此时尚不能指定真实方向。它返回选中前缀和模型内价值。主干保存历史末态、最后命令和最后回包。两条假设的候选在自己的虚拟反馈下运行。
- 依次调用 issue 和 receive。接收方核验帧号、已发命令和回包形状。未发令先收包、跳帧、重复收包、真实命令不一致、非有限值和提前揭示方向都会被拒绝。输入顺序按一个逻辑帧一条回包的实验合同，真实硬件乱序与丢包尚未接入。
- 恰好收到 8 个准备期报文后调用 cue。正负方向只在此时提供。只使用这个前缀的回包与两种事前预计响应计算重载概率，选中一条后缀，同时返回当前负载角、等效惯量和 20 拍预报的负载角、轴矩与电流。后续 issue 仍根据自己的实际回包逐拍计算低层命令，并非将虚拟命令照搬。监督层只有两次承诺，第二次以后不再更新机理质量。

在受控目录中将 tools/r39 加入 Python 路径后可这样接入已有的离线对象。cal 的四项带单例批量维度，命令、回包和选项形状依次为 (160,)、(160,3) 与 (2,20)。advance_sim 是仿真环境在接到本次发令后才求下一次回包的回调。

```python
from controller39 import Bundle, SingleMotor

def one_episode(u, packets, cal, options, seed, advance_sim, reveal_sign):
    bank = Bundle(seed, method="arrival")
    ctrl = SingleMotor(bank, u[:156], packets[:156], cal)
    first = ctrl.begin(u[156:160], packets[156:160], options)
    for k in range(160, 168):
        sent = ctrl.issue(k)
        ctrl.receive(k, sent, advance_sim(k, sent))
    state = ctrl.cue(reveal_sign())
    for k in range(168, 188):
        sent = ctrl.issue(k)
        ctrl.receive(k, sent, advance_sim(k, sent))
    assert ctrl.complete()
    return first, state
```

## 数值与时序核验

[CPU 内核核验](host_motor_check.json)在 128 条数值先导上逐项比较，动力学 19 个输出与 CUDA 结果相同。复杂证据的六个内积第一次统一按 0.002 绝对容差判断失败。一项约 2.936×10⁶ 的单精度统计相差 0.25，约一个相邻浮点间隔。保留原始差值，改成同时检查浮点间隔、缩放误差与网络实际使用的 asinh 差。六量相差最多两个相邻单精度间隔，缩放误差小于 2.11×10⁻⁷，asinh 差小于 2.39×10⁻⁷。没有放宽物理代价的 10⁻⁷ 判据。

[单实例先导](controller_check.json)通过时序拒绝与完整 28 拍调用。批量与单实例的浮点差可能经量化改变后续动作，不能把单物理步一致推广到所有候选。[图捕获先导](capture_check.json)在同一输入下，GPU 普通执行与捕获后重放的物理输出相同。首批五次准备决策在其他 GPU 工作并行时仍都超过 20 ms。后续正式计时包含主机与设备交换，按原样保留晚到，并分开 CPU 与 GPU。

## 从干净的受控运行目录执行

从 AB3 全部签收开始。每个脚本的测试入口只读旧记录，不需要实物。主测量与追加改令样本分开。

```bash
set -e
python -B tools/r39/host_motor39.py
python -B tools/r39/controller39.py
python -B tools/r39/controller_check39.py test
python -B tools/r39/controller_check39.py queue
python -B tools/r39/controller_check39.py queue --check
python -B tools/r39/captured39.py pilot
python -B tools/r39/captured39.py queue
python -B tools/r39/captured39.py queue --check
```

初标、加载和前 156 拍预热不计入首个新增四拍的处理时间。受控脚本的 timing_proxy 假定第一阶段超时时改回零准备，若第二次晚到则用原后缀。其余情况下复用批量参考在该前缀下的第二次选择。它只作时间影响诊断，不能等同于实际部署回合。
