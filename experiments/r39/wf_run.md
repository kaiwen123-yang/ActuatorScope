# 参数场景、信息规划与实际计量的执行顺序

AS-R39WF0 · [预定比较](wf_protocol.md) · [B 的前置估计](we_results.md)

[物理搜索](../../tools/r39/mx_wfsearch.py)以同一组名义先验和先行指令生成三个约束集合。旧 28 种动作先给每台名义装置选择不读包时的最优基准。控制器不会提前收到新的真实装置编号。每个可行集合中，全局最优盲准备保留，其他准备只有在知道全部隐藏参数后仍可能超过盲解时才继续计价。每个父的 878 种准备都有空间，空位用盲解填充，计价时跳过重复位置。

[计价](../../tools/r39/mx_wfprice.py)用相同的先验未来比较不同准备。名义两点在四包标准噪声下作区间积分。27 点采用 16 组正负成对观测扰动，每一假设共 32 个观测。给定实际已知的标定和指令，在各个虚拟世界中生成四包观测。分别用 joint 和 27 点物理读出估计各假设权重，选择允许的后缀，再在生成该观测的假设下核算代价。候选须在估计中同时优于直接读包和盲策略 10⁻⁷ mrad 才改变准备。这些积分结果只用于控制器选择。

[真实模拟观测](../../tools/r39/wf_sim.py)使用独立测量噪声和参数。分开执行[前五拍](../../tools/r39/wf_sensor.cu)和全部轨迹。预备第五拍必须在收到第四包之前确定。后续决策只读取原标定、已锁动作表、允许的后缀、收到的报文。每次做决定时，真实仿真只提供测量信号。先经[选令入口](../../tools/r39/mx_wfread.py)封存所有输出，之后[评分入口](../../tools/r39/mx_wfgrade.py)重放，分别核对相同信号的字节摘要和动作许可。主组用八个未知装置与每个装置八份未来，全部 64 份才算该父完整。评估集的端点与内部混合各四个，分别报分。另有四个改变过渡范围和滞后的条件，及 27 个原网格点。

|比较|动作决策|所回答的问题|
|---|---|---|
|direct、active|两者读包均用 joint，后一种预先考虑信息作用|付出准备代价后的主动净值|
|direct_blind、active_blind|相同准备，屏蔽新信息|机械作用和读包作用分别占多少|
|active_physics、nodiff、nocross、recurrent、raw|固定主动准备，只换后验读出|后验本身是否能选对动作|
|physics、physics_joint、physics_blind|按物理规则预选准备后，分别用物理、学习和屏蔽读出|收益来自准备还是读出|
|pair_direct、pair_active|只考虑名义两负载律|忽略装置误差的限制|
|buffer_direct、buffer_active 等|给内部预测留余量|余量是否能换来真实稳健性|

预先抽到的标定、装置和测量噪声在各方法之间配对。角度数值和两种驱动负担同时计。姿态与负载预测另看相同准备下的误差，不能跨准备把机械效应当作观察器的贡献。先按完整承诺做实际评分，再用[决策计时](../../tools/r39/mx_wfclock.py)在独立 CPU 单历史下读取已准备好的物理表并比较后缀。控制器计时与后端结束时间无关。

## 复算

D57 前置输入参考 [Z 批](zz_runbook.md)和[WC](wc_results.md)。原始工作目录只查状态或执行 verify。以下只在新受控区具备 wegrade 等前置回执后使用。CUDA 源文件用已安装的 nvcc 构建。

```bash
python -B tools/r39/wa_pool.py start guard wfsearch:1:1
python -B tools/r39/wa_follow.py start expected '[["guard","expected","wfprice:2:2"]]'
python -B tools/r39/wf_confirm.py start
```

最后的[衔接程序](../../tools/r39/wf_confirm.py)核对上游计价回执，依次提交选令、得分及计时。查询用 `python -B tools/r39/wf_confirm.py status`。核对用 `python -B tools/r39/wa_pool.py verify fourpacket` 和 verify fourclock。各预备任务的实际运行原样记录。
