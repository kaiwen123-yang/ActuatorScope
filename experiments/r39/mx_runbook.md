# MX 第一批运行与恢复

AS-R39MX19 · [科学结论](mx_summary.md) · [阶段汇总](mx_rollup.json) · [回执总表](mx_receipts.csv) · [公开结果索引](mx_public_index.csv)

## 不运行实验也能核对什么

在完整仓库根目录使用 Python 3.12 标准库。此命令不需要 GPU、训练材料或网络，不运行控制或读取测量原件。

```bash
python -B tools/r39/mx_public.py
```

核对 85 份 CSV/JSON 的文件长度、SHA-256、列宽与关键分母，检查本批 Python 语法和 MX 研究文档的本地链接，按源表重新生成图并比对。62 份文件与作业输出逐字节相同，23 份来自汇总、复核或签收导出。索引中的 job 表示图名、节点名与输出文件，derived 指向核算程序。只核验发布材料不能证明上游数据有效。还需对照各实验协议。[公开核验](../../tools/r39/mx_public.py) 的 --emit 仅用于受控发布环境首次生成索引，不覆盖已经存在的索引。

## D57 受控版本

本轮在 D57 以 [B20](https://github.com/kaiwen123-yang/ActuatorScope/tree/b2f8781f2d8ee5d0d5f62d4030428ff434957766) 的已核验树为起点开发。2026-12-29 北京时间已核 **32 个有效计算阶段，1,764 个任务，5,612 个输出，3,556,486,409 字节**。统计作业 out 内注册文件，不含源码、签收本身、系统缓存或历史失败尝试。跨阶段样本与训练种子会重复，禁止用任务或输出数作为实验独立分母。

使用原有受控环境时先 source 该 RUN 的 env.sh，再在 CODE 根目录核对。不要对普通 Git 分支假设 D57 工作树是完整展开的。发布工作区使用独立索引，必须对 RUN/base 和 RUN/tree 比较。下列前三条只检查，第四条只运行调度单元测试并使用受控临时夹具。

```bash
bash tools/r39/mx_suite.sh plan
bash tools/r39/mx_suite.sh status
bash tools/r39/mx_suite.sh verify
python -B -W error tools/r39/mx_suitecheck.py
```

## 自动衔接

从新的已授权 D57 运行环境完整复算时，准备 Python 3.12、NumPy、SciPy、PyTorch 2.8.0+cu128、MuJoCo 3.3.0、g++、tmux、flock 和原 RUN/env.sh。RUN 指向独立的受控计算目录，CODE 指向该版本仓库、保留固定几何和开发测量。只加载 RUN/data/h 中按 [P11](../../tools/p11_arm_sim.py) 锁定的两份几何、metrics.tsv、dev108 及其校验表。几何路径与空载数据不同。未获测量访问权就不能复算 field、其他支线按依赖继续。原始测量、逐帧数组、训练权重、优化器和签收保留在受控目录。出于公开范围，本仓库不提供这些输入的替代包。仿真核验与真实外检分开。

```bash
bash tools/r39/mx_suite.sh run
```

- [总入口](../../tools/r39/mx_suite.sh)创建 as39-mx-suite。[总调度](../../tools/r39/mx_suite.py)检查已有 tmux 与回执，按资源及依赖启动 as39-mx-图名。默认预算合计 23 个 CPU 工作位和至多 4 个 GPU 进程。每阶段还按剩余显存、CPU 和内存调整。工作位是调度预算，受同机其他工作、数值库及系统调度影响。显存按实际需要使用。
- [图内运行器](../../tools/r39/mx_flow.py)签收输入哈希、依赖、命令、开始与结束时间、退出码和产物 SHA-256。无挂钟截止，没有自动周期任务。作业完成、出错或人工停止后退出。先验证内容才将阶段计作完成。成功阶段不重跑。主进程退出后可读 RUN/r39/abcnext/coordinator.json 和相应 coordinator 包装的 .log 与 .exit。完整复查可给 verify 指定 --out 加一个尚不存在的目录。
- 失败后保留现场，只阻断下游。当前会话实际用多张图按研究结论分批开展。总入口在最后阶段接管正在运行的图，随后在全部完成的目录中再次运行，未重复下发。七项测试覆盖资源约束、独立失败、已有工作和内容篡改。没有另开第二套大规模计算来验证空目录全链重跑。
- 单图恢复前查对应 wrapper 日志、.exit、图的 state.json、manifest.json、失败尝试及实际进程。已排除仍有活跃进程且清单与输入完全相同时可用 `bash tools/r39/mx_tmux.sh 图名 --resume --workers 工作位数`。先按 plan 中对应预算替换中文参数。同名活动图不重复启动。源代码变化时保留旧图并登记新图。不要删除签收来强制重算。
- 总入口不自动写仓库、不发布数据、不清理文件，不启动设备或打开留出。发布前仍需人工核验实验判断、可公开范围和具体暂存差异。GitHub 连接异常不影响已签收的本地结果。

## 为什么回执表有 33 行

[MX7 纠错](mx_intervention.md)原 feedback 图的 44 个预测及执行节点有效，旧汇总使用错误的整段命令比较，因此原图失败。recheck 对这些上游任务核验后替代最后一个统计节点。两行合计一个逻辑阶段，绝不把两份汇总或失败尝试叠加。全新运行用 dualcheck。原 gate 序列化失败及 rescore 的两次失败现场也保留在受控存储。MX11 的 full3 虽执行正常，结果与十包对照重复，科学统计排除 512 条旧记录。不能把所有程序都退出为零写成研究全项达标。

## 依赖顺序索引

|用途|图名及入口|
|---|---|
|数值与首批|[gate](mx_numerics.md) → [pilot、wave](mx_wave.md) → [separate](mx_comparison.md)、[exact](mx_bound.md)|
|模型与控制|[folds、learn、test](mx_prediction.md) → [cross](mx_closed.md) → [space、branches、finetune](mx_geometry.md) → [dualcheck](mx_intervention.md) 和 [descent、interval](mx_control.md)|
|实测回放与辨识|[field](mx_piper.md)、[ident、encoder、drive](mx_ident_result.md)、[inverse、longid](mx_history.md)|
|制动复查|[transfer](mx_recovery.md) → [return、horizon](mx_tail.md) → [reject](mx_timing.md)|
|压靠与预载|[touch、calibrate、touchpolicy](mx_scale.md)、[contactid、offset](mx_unload.md) → [joint](mx_factor.md) → [stream](mx_timing.md)|

表仅作阅读索引，各任务还需相应共享模型的签收。机器执行顺序以 plan 为准。
