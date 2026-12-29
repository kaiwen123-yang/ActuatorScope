# 让 B 表达历史中可能看见的指令整形

AS-R39DX7 · [上一批的负结果](dx_prediction.md) · [失配下的控制失败](dx_control.md) · [生成签收](dx_shape.json)

**动机。** 上批共享小网络把库内的电流作用误差降低约 11%，在未建模限速和不对称死区上没有降低。只修正已有模型的参数，不能保证正确响应未执行的命令。此次增加描述内部整形状态的候选方程，分别检验更宽的物理假设、学习修订和额外训练标签的贡献。A、B、C 定义和单轴与整臂分工保持不变。全部仿真开发。

## 分组与反证

[程序生成](../../tools/r39/dx_hidden.py) · [新分组](../../tools/r39/mx_dxshape.py) · [同数据重训普通时序方法](../../tools/r39/mx_dxshapefit.py)

- 与 [DX2](dx_data.md) 同时钟、带载制动与返回、同父两程序训练、两种开环与六种真实反馈执行。训练根 4014101 的 3072 父各有 memory 和一个平滑整形程序。round 用连续小信号抑制和双曲正切限速。compress 有死区和四次方平滑限速。两者都有方向不对称，允许正负偏置。调试和误差校准根 4014102、4014103 分别 192 父、三个程序。
- 新核对根 4014104 的 192 父。memory 是已见方程未见参数。rate 是硬限速，play 加方向相关速度及不动作区。reversal 是新的反向驱动条件，限速还取决于当时转子的运动方向及速度。switch 与 memory 保持相同前史，900 ms 未通知地改变比例增益。训练没有这些核对父，也没有直接使用 rate、play、reversal 或 switch 数据。研究人员已从 DX2 和 DX5 知道前两类和突变的失效，不能称为盲外检。
- 共 66,048 条分支，训练 49,152、调试和校准各 4,608、新核对 7,680。没有触发电机请求饱和。64 父核查新程序命令生效顺序、重启接续以及固定目标时整形器不背离输入。dxshape 123/123，包装退出 0。更丰富的驱动随机性不代表真机。
- 检查首四拍 P2 作用角和电流的 RMS，分开已见、rate 与 play 等权、独立 reversal、未知切换四组。另列三窗状态、峰值、力及控制，按父配对。主要看网络修订相对**相同方程、相同报文、相同更新次数**的纯物理版本是否有增量，同时保留知道硬限速方程的强对照。不能把扩大方程库的贡献归给网络。

## 局部模型为何需要显式保留指令状态

[整形器和导数](../../tools/r39/dx_rate.inc) · [观测器](../../tools/r39/dx_rate.py) · [多假设](../../tools/r39/dx_mixture.py) · [训练](../../tools/r39/dx_learnrate.py)

在已生效的指令与内部参考之间定义 $e=u^{eff}-z$，而非把新命令立即加在转子上。保留三种解释，均含转子摩擦记忆。第一种线性跟随。第二种加平滑限速。第三种再加死区和正反不对称。对 $h_b(x)=\sqrt{x^2+b^2}$，近似方程为

$$
r=e-\frac{h_c(e+d)-h_c(e-d)}2,\quad
v=kr,\quad s=\frac{h_f(v+L)-h_f(v-L)}2,\quad
\dot z=s\left(1+\alpha\frac{s}{\sqrt{s^2+0.047}}\right).
$$

其中 $c=0.00025$ rad、$f=0.13$ rad/s。标准域映射使 $d\ge0,L>0,k>0,|\alpha|\le0.4$。$h_b$ 为偶函数且导数绝对值不大于 1，所以 $r$ 是过零且单调非减的函数，$s$ 与 $v$ 同号，$|s|\le L$。最后的倍率为正，故固定输入下 $\frac{d}{dt}(e^2/2)=-e\dot z\le0$ 且 $|\dot z|\le1.4L$。这只是整形环节性质。没有证明反馈控制全局稳定、安全或硬实时。

- 每种解释分别保留 49、55、67 个标准坐标，沿实际历史逐次更新五次。更强的 hard 对照使用硬截断、硬死区和已知方向函数，仍自行由历史选模型和估计参数。它在 rate 和 play 上知道转移形式，在 reversal 上没有速度关联限速项。强库的先验差异单列。
- 神经更新在上次线性化得到的后验坐标内写入。候选动作之间只用一份慢参数，选择或修订信号只依赖已收到的报文。route 只学选解释。telemetry 只从角度电流训练修订及选择。paired 同时利用动作效应与两个程序的动作效应差。privileged 再加仿真速度、轴矩、峰值监督。损失的教师是候选后果，未使用真实程序类别与参数标签。固定三种子 40401 至 40403，各 928 次更新。选择对应单一方程继续，软权重用于训练，未来真实命令不参与推理。
- 共同数据上重训 raw、gru、gru_joint、joint，每法 40301 至 40303 三种子，各 2560 次更新。前一批的权重不替代本次重训。启动时训练和核对尚未完成。

## 复算

DX9 更正。下面保留 DX7 的历史启动记录。旧 dxshapefit 汇总字段名有误，新复算跳过该图及其连接，在 dxlearnrate 后按 [新评分和训练入口](dx_shaperesults.md) 使用 dxnewfit。

先按 DX1 准备数值对象。使用 [前置检查与切线生成](../../tools/r39/mx_dxmixture.py) 和 [训练任务](../../tools/r39/mx_dxlearnrate.py)。先启动 dxshape，再创建前两个连接。待 dxmixture 包装出现后再建最后一个连接。后一图只在前置图签收且包装成功后开放，无固定完成时间。验收命令在各图终止后执行。

```bash
bash tools/r39/mx_tmux.sh dxshape --workers 10 --gpus 0
bash tools/r39/dx_link.sh dxshape dxshapefit --workers 4 --gpus 4
bash tools/r39/dx_link.sh dxshape dxmixture --workers 11 --gpus 0
bash tools/r39/dx_link.sh dxmixture dxlearnrate --workers 3 --gpus 2
for g in dxshape dxmixture dxlearnrate dxshapefit
do
  python -B tools/r39/mx_flow.py verify "$g"
done
```
