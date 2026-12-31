# Y 系列研究复算与故障记录

AS-R39YZ1 · 2027-01-01 北京时间 · [每日记录](../../logs/daily/2027-01-01.md) · [W 的上游](wz_runbook.md) · [算法](yx_loop.md) · [研究结果](yz_summary.md)

## 公开部分可独立检查

在本提交的工作树根目录，用 Python 3.11 或更新版本，不开优化选项。公开检查不运行仿真、不加载任何训练权重，也不会访问设备。检查命令如下。

```bash
python -B tools/r39/zz_audit.py
python -B tools/r39/wz_check.py
python -B tools/r39/yz_replay.py plan
python -B tools/r39/yz_check.py
```

- [公开文件](yz_index.csv)列出本批代码、表格、说明与图形的字节长度和摘要，按 LF 处理换行。四张清单不将自身计入散列。[任务图](yz_stages.csv)、[训练](yz_training.csv)及[队列](yz_queues.csv)记录受控运行的摘要与依赖。每个图、计算节点、训练种子、系统和重复条件分别计数。
- [公开检查](../../tools/r39/yz_check.py)核对依赖顺序、摘要、代码语法、链接、表头和分母。[数值核验](../../tools/r39/yz_claims.py)回算每个方法的完整父、恢复与失去、原始精确检验、测量组合、时间汇总和关键误差分解。不把本地摘要称作第三方签名。图由 [绘图程序](../../tools/r39/yz_figure.py)直接读取已签收的公开表格生成，图形重绘另需 Matplotlib 与 NumPy。`python -B tools/r39/yz_figure.py factorial preview` 输出 PNG 的 Base64。`write` 只创建原先不存在的 SVG。

## 原受控结果与重新计算分开

原 D57 研究区域保留了实验输入、环境、权重、原始轨迹、失败证据、tmux 与节点回执。回到同一准备好的研究工作树，只读核对原结果如下。

```bash
source ../env.sh
export CODEX_HOOK=0
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
python -B tools/r39/yz_check.py --private
python -B tools/r39/ys_storage.py
```

其中 `--private` 逐项验证输入、实际命令、依赖、退出状态及输出摘要。凡已向本批公开的 CSV、JSON 结果均需与原图成功节点输出同内容。`ys_storage.py` 是原服务器已去重结果的只读核验，不是全新计算的依赖。服务器经过核验后才清理重复区段，唯一的训练与复算材料没有随上传删除。见[存储说明](ys_storage.md)。

若在具备受控输入的全新运行区域从头计算，先按 [Z](zz_runbook.md) 和 [W](wz_runbook.md) 的说明准备上游。保留资源相匹配的 MuJoCo、编译器、PyTorch、CUDA、科学计算环境与环境脚本。确认 `RUN`、`CODE` 指向新区域，且 Y 的计算图均不存在。勿在正在训练或已签收的运行目录执行新链。确认资源后由 D57 对应工作树启动。

```bash
source ../env.sh
export CODEX_HOOK=0
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
python -B tools/r39/yz_replay.py start
python -B tools/r39/yz_replay.py verify
```

最后一条仅在队列结束后检查新的受控计算。`start` 一次登记所有组的独立 tmux 等待关系。每个上游签收结束后才允许启动下游，失败退出，完结退出。没有到点停训。原实跑采用多条研究队列交叠，干净复算按依赖归组，时钟组单独执行。复算不要求物理时钟读数相同。全新训练也不保证字节相同，不能用它替换原回执。只凭公开仓库可以完成数据和逻辑核验，无法恢复全部私有输入。本次核对原图与重算入口，未把整套新链从零独立重跑一次。

## 失败与修订入口

- `yatangent` 初次传感切线检查缺少基函数绑定。保留最初失败图，用 `yadirect` 复算，`yameter` 为共用代码。`ycref` 导入来源有误，在正式建图前退出，使用 `ycbench`。复现只走修订路径。
- `yoplan` 固定训练均值的精度不一致，47 个原成功分块也不计入成绩。使用 `yofixed` 统一双精度，复算整组，`yorun` 独立执行，`yofinal` 汇总。[更正证据](yo_corrected.md)。
- `yrprior` 在 443 的原缩步版本配对检查失败，不能把权重 0.95 的小动作配给权重 3。使用 `yrfixed` 与 `yrreview`，新组保持原版本。[处理过程](yr_bound.md)。
- `yuvariance` 没有在五维数据中显式取出控制轴，维度断言触发。改由 `yufactors` 在控制轴上取切片，再检查 4,096 种结果组合。原计算图没有提供有效分数，详见[分摊](yu_effects.md)。
- 因上游失效而跳过的等待队列也按其原退出状态保留。在计算图登记前已弃用的三份草稿仍位于相应私有失败回执旁，检查程序同时核对原摘要。它们不参与新链。
- 所有单个检查以相应试验的数据边界为准。依赖未准备完时请用 `yz_replay.py plan` 核对顺序。旧日期记录的已取代步骤只用于追溯原因。

## 本轮复查覆盖范围

Y 的干净复算顺序包含 36 组、97 个成功计算图。原运行保留四个失败图，四个失败节点和两个受阻节点。汇总中的 signed 包含失败图内已经完成的 48 个分块，统计研究结果时只采用成功图的输出。86 条原队列中有 11 条按错误退出，含失败上游造成的中止。失败图与失败队列并非一一对应，不能把它们相加当作失败试验数。

五组训练分别是发令响应、峰值变化、历史状态估计、额外报文和方向二阶矩，共 162 次初始化，362,550 步。程序逐条核对每次训练所用父数、步数、种子组合、输出及损失记录。重复闭环、按原命令复算以及使用额外真实信息的诊断都不是新训练。

读数表中 `yy_wire_errors` 和 `yy_model_errors` 的方法含义见[幅度检验](yy_response.md)。复核程序还核对了方向响应、相同输入求解、实钟发令、三组排序代数例子、组合平均、配对反号、选择上界与最后一次固定动作执行。十份测量的 `yyclosed` 必须在 `yyforward` 完成后运行。它只产生当前版本的执行和保持复查，原版本成绩取自 `yvexec`。
