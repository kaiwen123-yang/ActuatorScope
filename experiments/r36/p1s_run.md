# P1S 在 D57 如何接续与复算

**AS-R36P1S5 · 2026-12-23 · 批次运行说明。** [目的](p1s_plan.md) · [模型](p1s_train.md) · [评分](p1s_eval.md) · [主动信息](p1s_acquisition.md) · [入口](../../tools/r36/p1s.py)

## 先核对，再接续

在受控 D57 环境导出原有 RUN，从仓库根运行下面的只读命令。训练使用独立工作树，全部大文件留在 RUN。不要将私有文件、本地用户名或机器路径写回公开仓库。

```bash
python -B tools/r36/p1s.py status
tmux list-sessions
nvidia-smi
```

status 的计数只代表文件存在。每一份训练的源、数据、先导、轮次和退出码要从权重回执和总回执核对。复算阶段见下表，持续跟随的会话在依赖项没有产生且上游已退出时失败。失败证据不删除。以最近一次有效接续为准。先看原会话，已有同一作业就不重复启动。

|环节|实际会话与证据|
|---|---|
|数据与拟合|as-p1sgen、as-p1sbase、as-p1sbend、as-p1sworld、as-p1spack。对应 RUN/p1s/state 下 generated、base、bend、world、packed 五份 JSON。旧权重受控回放在 as-p1slegacy2 完成，首次误用读取入口的日志仍保留。|
|六路训练|as-p1strain。在 RUN/p1s/logs 下看每份模型的日志、resume 下看恢复点、models 下看末轮权重与摘要。只读模型旁的正式回执。29 个模型签收完成后才有 trained.json。|
|预报和评分|as-p1sforecast、as-p1sscore2、as-p1saudit、as-p1sdirections。首次评分请求了不存在的归档字段，已更正。预报先锁定每模型、菜单的阈值。三物理、两主方法签收后先算 72 和 52 项。另用 2,500 次分层重抽复核等换案率。全部完成后才做方向汇总。|
|等时探测|as-p1sacqdata、as-p1sacqworld、as-p1sactivetest、as-p1sactive、as-p1spaid。文件均在 RUN/p1s/acquisition。先用共同历史和假设报文算 decision 并签收，再从 packet 分别更新各候选，写 post 后才在评分器读取 label。所有分支逐行独立，取已登记分支时不参考其他分支的真实反馈。|
|交叉核算|[探测选择](../../tools/r36/p1s_active.py)与[配对计分](../../tools/r36/p1s_paid.py)。ABC、GRU、flat、detach、untyped 各 3 种子。跨模型固定第一个选择，分别比较第二个选择。按半个样本数再偏移七个位置，循环置换第一项决定，保持整组剂量分布。|

## 从空运行目录重算

实用环境为 Linux、Python 3.12.3、NumPy 2.3.2、SciPy 1.18.1、PyTorch 2.8.0+cu128、g++ 11.4、nvcc 12.8、tmux，图表另需 Matplotlib。只使用已核对的同项目环境。公开仿真主组可按仓库代码新生成，旧 P1R 权重和上一轮历史样本只用于另行回放。需要约百 GB 空间，保留续训和复算所需空间。设置独立 RUN 绝对目录，勿与现有作业混用。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -n "$RUN" && mkdir -p "$RUN" && tmux new-session -d -s as-p1srun "env RUN='$RUN' python -Bu tools/r36/p1s.py all >> '$RUN/p1s-run.log' 2>&1"
```

一次入口依次调用 data、train、evaluate、acquisition、verify。没有后台截止时刻。两个拟合族并行，主训练按可见空闲显存最多六路，预报和评分在训练后顺序复算。也可单独执行上述子命令。训练使用每轮断点，已签收的模型按摘要跳过。verify 核对训练、预报、动作和汇总签名，并从父级数据重算主判。保留完整的独立输出才能复核。实际上本批在 tmux 中按上表分阶段并行，未为测试入口从头重复训练。保持新的 RUN 和源版本一致，不能把改写后的代码签名填到旧结果上。

## 限制

先导仅作接口验证。多种假设的合成报文是试算，不能当作新测量。空换案、零信息、负担增加、某个负载或静置长度的退步都要保留。仿真负担仅用采样时点，无封存外检、实物或真实闭环。

## AS-R36P1S7 追加复算

完成上面的主流程后，再在同一 RUN 依次执行下列命令。本项与主训练并行登记，独立于 72、52、12 项。按实际会话核对 as-p1sstrictdata、as-p1sstrictfeat、as-p1sstrict、as-p1swrites、as-p1scheckgru、as-p1scheckabc、as-p1sreusegru 和 as-p1sreuseabc。结果在 RUN/p1s/reports、RUN/p1s/intervention 和 RUN/p1s/strict 下。

```bash
OMP_NUM_THREADS=18 python -Bu tools/r36/p1s_strictdata.py raw
python -Bu tools/r36/p1s_strictdata.py pack
python -Bu tools/r36/p1s_strict.py
python -Bu tools/r36/p1s_writes.py
for model in gru abc
do
  python -Bu tools/r36/p1s_streamaudit.py "$model"
  python -Bu tools/r36/p1s_reuse.py "$model"
done
```

[p1s_writes.py](../../tools/r36/p1s_writes.py) 保持 ABC 的三份主权重、已编码报文、所有物理参考、C 阈值和其余状态更新路径。只在 observe 时把惯量、干摩擦、接触参数、快形变四种权限分别置零，另加全部置零。此处只阻止测量驱动的专用槽写入，快路径仍然能吸收报文，传播中的内部交换仍在。逐拍检查指定槽写入量为零，并对完整路径逐点核对归档。以完整方法相对干预方法的增益计算，独立比较含正确物理族的 18 个预报切点及每根末次交互、收益和越界，五种干预共 285 项。以单侧 0.025/285 给出配对 t 下界，这是离线诊断。

[p1s_reuse.py](../../tools/r36/p1s_reuse.py) 从已维护的时钟、八世界状态、四拍回放起点、最近命令队列、方向矩阵和已同化神经状态直接计算候选。GRU 先导 5 父的[重用计时与误差](p1s_reuse_gru.json)对应 D57 六路训练时的共享 GPU。原接口在 CPU 做神经传播，重用接口在 GPU 批处理，不能把时间差单独归于消除重放。两条路径均需检查首个探测索引、信息值和候选共享状态，不部署实物。
