# AS-P07B　两步宽灰箱的独立离线入口

[离线程序](../../tools/p07_gray.py) · [GPU 与 CPU 核验表](../../results/p07_gray.csv) · [冻结预测](../../results/p07_predictions.csv) · [预先约定](p07_protocol.md) · [共享标定](p07_active.md)

按 P07 判据选定 wide2 作为下一阶段的台架对照。**当前只验证了离线计算和已冻结模拟结果的对应关系。** 入口不读写硬件，不发布运动指令。所选增益仅说明给定仿真模型的候选排序，不能直接用作实机控制参数。

## 单次推断

只需 Python、NumPy、JAX，以及同目录下本项目的 [mm_physics.py](../../tools/mm_physics.py) 和 [joint_dynamics.py](../../tools/joint_dynamics.py)。不需要 NeuralActuator 源代码、Flax、训练权重或外部模型服务。运行核验另需 SciPy 和本地 P07 已冻结输入、标定及预测。实测 Python 3.10、JAX 0.6.2、NumPy 2.2.6。

输入 `sample.npz` 必须包含两个有限数值数组。以下形状对应单条记录，接收和评分的时间步长均为 1 ms。

| 数组 | 形状 | 定义 |
|---|---|---|
| history | 120 × 6 | 从最早到最近的 120 个接收槽，结束于任务切点前一拍。列依次为已发目标 rad、收到的转子折算角 rad、因果差分角速度 rad/s、包龄 s、重复包标志 0 或 1、电流测量 A |
| reference | 200 | 切点起已知的完整位置目标 rad。保留逐毫秒值，控制器内部每 17 ms 更新一次 |
| 可选 calibration | 6 | 单独的 NPY 文件，前三项为标准化惯量、摩擦、内环尺度，后三项为非负精度权。首三项对应的物理量为 $0.77+0.27z_1$、$1+0.20z_2$、$210+65z_3$ Hz。不能直接填原始物理参数 |

在仓库根目录运行。默认标定向量为六个零。输出必须为新文件。

```bash
python -B tools/p07_gray.py --input sample.npz --output zero_result.npz
python -B tools/p07_gray.py --input sample.npz --calibration calibration.npy --output value_result.npz
```

Python 也可直接调用 `from tools.p07_gray import predict`，再执行 `result = predict(history, reference, calibration)`。省略第三个参数即为 zero。直接导入时建议在启动前设置 `JAX_DEFAULT_MATMUL_PRECISION=highest`，保持与核验条件一致。

要从已冻结的标称确认折构造第一个输入和对应的 value 标定量，可在根目录执行

```python
import numpy as np
from scipy.io import loadmat

x = loadmat("local/p07/confirm_inputs.mat", variable_names=["past", "ref"])
np.savez("sample.npz", history=x["past"][-120:, :6, 0], reference=x["ref"][:, 0])
with np.load("local/p07/confirm_cal.npz") as c:
    np.save("calibration.npy", c["value"][0, 0])
```

同一父与源的四条任务共享一份标定。换用其他列时，第 $i$ 条历史取零基编号 `i//4` 的标定，标称与压力分别取第一维第 0 和第 1 项。

## 输出和方程

两次历史更新中，第一步由原双惯量模型给出共同初值，第二步对 15 个变量作带稳健权、正则和阻尼的更新。可选标定只作用于第二步的三个参数方向。每条分支从同一切点起步，首拍使用历史最后下发的命令。PI 和差分两族分别根据各自预测位置形成反馈，增益为 0、0.2、0.4、0.6、0.85。各族内按双精度跟踪 RMSE 最小值取编号，完全并列取较小编号。

| 输出键 | 内容 |
|---|---|
| qhat | 2 × 5 × 200，按族、增益、时间排列，预测切点后第 1 至 200 ms 的负载角，单位 rad |
| cost_mrad | 2 × 5，相对于完整原始目标的跟踪 RMSE，比较 $q(t+1)$ 与 $r(t)$ |
| choice、gain | 每族的零基编号及所选模拟增益 |
| estimate | 切点负载角、角速度、电流、外积分、传动轴转矩、惯量比、摩擦倍率、PI 设计频率，依次为 rad、rad/s、A、N·m、N·m、无量纲、无量纲、Hz |
| state_fields、families、gains | 状态字段名、控制器族顺序和候选增益表 |

## 交叉核验

在本机 WSL 环境运行以下命令。仅指定 `--verify` 时使用当前 JAX 默认设备，省略 `--write` 不覆盖已发布核验表。

```bash
export JAX_PLATFORMS=cuda,cpu JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 0-5 python -B -u tools/p07_gray.py --verify --both --write
```

复算前核对原来 wide2 两档缓存的预测、选择和隐变量 SHA-256。每行覆盖 64 父、1,024 条任务、两套接收条件共 2,048 段历史，批量 128。每段产生十条轨迹、两个选择。下表为相对于冻结 GPU 结果的数值偏差，不是相对于任务真值的预测误差。

| 设备 | 标定 | 最大角差 mrad | 全点 RMS 差 mrad | 选择翻转 |
|---|---|---:|---:|---:|
| RTX 5080 Laptop | zero | 0 | 0 | 0 / 4,096 |
| RTX 5080 Laptop | value | 0 | 0 | 0 / 4,096 |
| CPU | zero | 0.261642 | 0.003135 | 0 / 4,096 |
| CPU | value | 0.284325 | 0.002594 | 0 / 4,096 |

GPU 复算的切点状态和隐变量也与原缓存逐值一致。CPU 存在跨设备浮点偏差，各字段最大差见核验表。每设备每档另抽 8 段调用单条 API，最大角差低于 $2.39\times10^{-7}$ rad，64 个增益选择全部一致。CPU 命令行用首条标称输入分别验证默认和给定标定的文件输出。表中记录入口和两个本地依赖文件的字节 SHA-256。所有重放都未使用任务真值，重复运行不增加独立样本数。
