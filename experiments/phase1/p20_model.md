# AS-P20B　MATLAB 机电耦合模型和执行入口

[预定八组](p20_protocol.md) · [配置](../../matlab/p20_config.m) · [仿真](../../matlab/p20_sim.m) · [批处理](../../matlab/p20_run.m) · [源数据](p19_dataset.md)

## 运行方式

MATLAB R2025b，在仓库根目录执行。root 指向已生成的 P19-RK4-64-v1，work 为独立的本机输出目录。先核对 [P19 逐片摘要](../../results/p19_manifest.csv) 中 dev 的 inputs、labels。仅用 dev，不能把这些用过的历史另作正式确认。每次读取一片，按配置顺序释放数组。没有 CAN、串口、网络或设备调用。

~~~matlab
addpath('matlab')
root = getenv('P19_DATA');
work = fullfile(pwd,'local','p20');
p20_run(root,work,0)
p20_run(root,work)
names = ["L0","L1","L2","L3a","L3b","L4a","L4b","L4c"];
p20_run(root,work,0,names,64)
p20_run(root,work,32:32:224,"L2",64)
~~~

七条候选从同一模型自己的历史终点分叉，各自封闭反馈。每一档模型都重新生成历史。禁止将 P19 的未来电流、末态、真实轨迹用作动力学输入。已知程序为目标、增益、外部负载、仿真物理参数及预载。外载和参数对仿真器已知，不能由此声称学会从观测辨识它们。T1 用前一时刻内部驱动侧角度，按 0.1 mrad 模拟分度量化。更新命令的间隔为 17 ms。外层位置参考、控制器和饱和规则沿用 1 ms 采样，时延队列和滤波器仅在外层更新。完整计算 200 ms 每个候选，不在中途从七案中重新选优。

## 机械侧

总驱动侧等效惯量 J=0.0008766 kg·m²。负载惯量、刚度、间隙、驱动策略和扰动来自同一 P19 模拟父。L0 与 L1 仅有驱动黏性阻力，L0 刚体极限使用总惯量，传动反力由负载角加速度及外载反推。L1 线性指机械连接，外部控制环保留限幅。L2 继续用[原四阶模型](../../matlab/p19_rkstep.m)的非线性函数形式和摩擦律。

每段连接的扭转量为 δ，速度差为 Δω，令 $g=\tanh(\delta/b)$，当间隙 b 为零时取 g=1。传递力矩为

$$
T=k(\delta-bg)+c g^2\Delta\omega .
$$

L3a 与 L3b 以 10% 或 30% 的 J 分给中间级，其余保留给驱动级。两处连接各取原刚度、阻尼的两倍和间隙的一半。匹配总惯量、串联静柔度、总间隙尺度和线性啮合极限的一阶阻尼。中间级按两处转矩之差加速，负载由末级传动轴矩减外载加速。未主张三惯量是 AK60 的真实齿轮拓扑。L4c 使用 L3b 机械结构。

## 电气侧直接与机械侧耦合

L0–L3 使用原一阶等效电流环与 0.5994×Iq 名义驱动力矩。L4a、L4b 和 L4c 以理想位置定向、幅值不变 Park 约定、表贴式等效 PMSM 和平均电压逆变器取代一阶电流环。N 为减速比，p 为极对数，v 为输出坐标下的驱动侧角速度。以下为离线模拟方程，端口功率符号取向电机输入为正。可对照 [MathWorks PMSM DQ0](https://www.mathworks.com/help/simscape-electrical/ref/pmsmdq0.html) 及 [电流控制器](https://www.mathworks.com/help/simscape-electrical/ref/pmsmcurrentcontrollerwithprecontrol.html)。

$$
\omega_e=pNv,\qquad
L_d\dot i_d=v_d-Ri_d+\omega_e L_q i_q,\qquad
L_q\dot i_q=v_q-Ri_q-\omega_e(L_d i_d+\psi).
$$

$$
T_m=1.5pN[\psi+(L_d-L_q)i_d]i_q,\quad
P_{dq}=1.5(v_di_d+v_qi_q),\quad
P_{cu}=1.5R(i_d^2+i_q^2).
$$

驱动角速度在每个积分子级反馈给反电势与交叉耦合，电磁转矩同时进入机械方程。温升为单节点代理，热容 12 J/K、散热系数 0.45 W/K，$R=R_0(1+0.0039\Delta T)$。L2 兼容旧版标量热源，L4 使用三相铜损，跨族差异不全来自电流控制器。磁场能量 $W=0.75(L_di_d^2+L_qi_q^2)$，核对 $\int(P_{dq}-P_{cu}-T_mv)dt-\Delta W$。另独立核对总角动量与负载角动量。回馈能量为理想平均电压端口的负功积分，不能用于判断台架电源吸收能力。

FOC 为 16 kHz 双 PI，d 轴参考零，q 轴参考取限幅转矩除以 0.5994 后再限于 ±6 A。仅是模拟参考上限，实际电流可能过冲。带宽使用 P19 各组参数，比例和积分增益分别取 Lωc、Rωc，包含名义反电势与交叉解耦前馈。电压矢量模长饱和到 Vdc/√3，差值以 R/L 回算给积分器。电压在采样周期内按 dq 坐标保持。主批每毫秒 32 个 RK4 步，细化 64 步时固定 PI 更新次数。L4a/c 采用 24 V，L4b 采用 48 V。未建模未知厂商固件、弱磁策略、非理想功率器件、母线动态或绕组热场。

## 常数口径

- [CubeMars 产品规格](https://www.cubemars.com/product/ak60-6-v3-0-kv80-robotic-actuator.html)给出 14 极对、减速比 6、星形绕组、线间电阻 595 mΩ 和电感 676 μH。按对称等效取 R₀=0.2975 Ω、Ld=Lq=338 μH，真实 dq 电感未测。
- [V3 手册第 31 页面附近](https://www.cubemars.com/data/cms/202610/ak-series-motor-module-v3-driver-software-user-manual-en.pdf#page=31)给出 AK60-6 KV80 的 Iq 换算系数。为使理想输出坐标和 P19 的 0.5994 N·m/A 对齐，反算 ψ=0.5994/(1.5×14×6) Wb。协议电流和本模型峰值 dq 电流按相同数值处理仅为假设，未做独立标定。产品页电流 ADC 不作 Iq 限幅。未将 0.5994 再乘减速比。

## 数据口径

每个分片的 trace 为 256×7×200×3，分别是毫秒末负载角 rad、毫秒初 Iq A 和毫秒初末级轴矩 N·m。prices 为各轨迹完整跟踪 RMS，单位 mrad。examples 仅保存首父八段的全部 11 个观测通道。branchStats 的 17 列按顺序为子步末峰值电流矢量、绝对 Id、驱动侧折算角速度、子步初峰值轴矩、两端峰值扭转、电压需求峰值、实际电压模长峰值、每毫秒转矩截断比例、电流参考截断比例、每次 PI 电压饱和比例、正输入能、负输入能绝对值、热源积分、电磁机械功、最大累计磁能残差、总角动量残差和负载角动量残差。非 FOC 档位的电压和电端功率字段为不适用，底层零占位，不按电气实测零值解释。
