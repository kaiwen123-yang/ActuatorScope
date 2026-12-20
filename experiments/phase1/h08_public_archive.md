# AS-H08　单电机方案的公开数据归档

2026-12-20，北京时间。按[单台 AK60 替代方案](h07_single_motor.md)核对公开原始输入。归档根目录为项目内 `data/raw/public/`，下文路径相对于它。已有源文件按字节复用，第三方原件、许可证原文、测试文件和离线工作产物均不加入 Git。这里只说明开发所需的输入，不声称镜像了各机构的完整发布站点。

## 优先入口

|用途|位置|内容和限制|
|---|---|---|
|变负载|P11/pace_slice.zip|[ETH PACE](https://doi.org/10.3929/ethz-c-000783505) 单驱动 4 个 NPY 数据成员，含实测轨迹、参数、电流记录和模拟轨迹。将已有文件中的数据成员重新封装成普通 ZIP。15 条实测轨迹，五种负载各三档增益。未收整机视频与无关目录。兼容现有读取器，禁止用不受限的 pickle 加载未知对象。|
|角度、转矩与附加负载|NAD/data/franka/|[NAD 固定版本](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/data) 包含 35 个 Franka 路径及 OMX 350、SO-101 100 个路径。只取原始 CSV，省去同数据的 Parquet、视频与权重。|
|双侧角度|P11/kr300/raw_data/|[KR300](https://tulaut.github.io/ds_IndustrialRobot) 12 个原始 MAT、72 段，前三轴有次级编码器。单独核对 MAT，不重复保存外层 RAR。|
|冷启动、变负载|P11/nist1.csv 至 nist18.csv|[NIST UR5](https://www.nist.gov/el/intelligent-systems-division-73500/degradation-measurement-robot-arm-position-accuracy) 18 份，六工况各三份。|
|温度与摩擦|DaRUS-5015/v1/|[Bauer、Neher 等，2025，DaRUS-5015](https://doi.org/10.18419/DARUS-5015)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。5 份辨识、8 份验证和 2 个原作者 MATLAB 脚本。源文件 381731 沿用已存的 identification_theta_dot=1p5708.csv。新增验证文件只做归档和校验，未据此调参。|
|增益与工况|P11/xl330.zip、P11/sts.zip|[BAM](https://bam.readthedocs.io/en/latest/usage/actuators.html) 两个原始包，对应 358 和 100 条记录。|

其他输入均由已有缓存恢复。P11 下同样包含 [EMPS](https://www.nonlinearbenchmark.org/benchmarks/emps)、[CED](https://www.nonlinearbenchmark.org/benchmarks/coupled-electric-drives)、[UR10e V3](https://data.mendeley.com/datasets/xsnpgfz5mb/3) 既有 33 个文件、[UniTraj 的 BeT kitchen](https://huggingface.co/datasets/Joseph-Yin-2004/UniTraj/tree/d6d4990a777b3bf855e42e65cfcd4f625b5e6a9b) 三个数组，以及 [DFKI 和 TMotor 两个既有对照](../../docs/14_电机与传动数据.md) 的 43 和 7 份 CSV。既有指标和限制见 [P11 评估](p11_public.md)。

## 重复和数据权限

- FILES.csv 记录来源、路径、长度和摘要，SHA256SUMS 列出 622 个输入路径，含 2 个配套脚本和 1 个许可文件。611 种不同内容合计 2,350,003,036 字节，按内容计，不含文件系统开销或另存的目录索引。该摘要固定在本次归档，后续新增文件另记。
- NAD 有 485 条 CSV 路径，474 份字节不同的内容。OMX 两个目录中的 pick_place_empty 重复 10 份。Franka 的 test/200_006.csv 与 train/200_007.csv 对应同一个上游 Git 对象。归档用硬链接保留各名称，请只读使用。NAD/unique.csv 为保留原训练记录优先的单份索引，382 条训练、44 条验证、48 条测试。NAD/duplicates.csv 列出排除的 11 个别名。若遵守原发布划分，须单列跨折重叠。相同内容只保留一份仍不证明不同轨迹统计独立。
- P11 只用 NAD 原训练和验证部分去重后的 426 个单元。既有最高负载等已看过的拆分只用于开发。未用其他平台数据充当 AK60 的带载或轴矩标签。下载或散列检查本身不代表完成新的模型测试。

## 离线复核

从包含受控输入的项目根目录运行。首条只需 Python 3.10 以上，核验所有条目及四个压缩成员。第二条需 NumPy、SciPy，使用新的本地输出目录，不加神经训练开关。第三条复算六份专项表。其他原研究用法按 P11、P09 报告执行。

~~~sh
python -B -m tools.public11.archive_check --export
python -B tools/p11_public.py --raw data/raw/public/P11 --na data/raw/public/NAD --out local/public/replay/out --work local/public/replay/work
python -B tools/p11_public.py --raw data/raw/public/P11 --out local/public/replay/special --special emps repeat unitraj ur10 ros
~~~

实际复核中，输入表 995 个单元、5,965,953 行、71,646 个候选切点和拆分表 2,180 行分别与仓库原表逐字节一致。恢复 24 个评价问题的 3,446 条非神经评分和 194 条汇总。评分表 5 行有末位差异，逐记录 RMSE 均相同，汇总表 1 行存在约 10⁻⁹ 的数值差异。六份专项表中五份逐字节一致，EMPS 另有不超过约 4×10⁻⁷ 的数值差异。TMotor 文字结果规范换行后相同，DFKI 三份日志有末位差异，最大绝对差约 10⁻⁶。保留原输出，未以重算表覆盖。
