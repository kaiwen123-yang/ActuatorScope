# D57 的接续顺序和只读核验

AS-R39H5 · [实验总入口](README.md) · [原始对象](public.md) · [检查工具](../../tools/r39/audit_queue39.py) · [隔离测试](../../tools/r39/check_audit39.py)

## 怎样读当前状态

加载受控工作目录上一级的 env.sh，以原 RUN 和 CODE 为准。以下只查看状态，不会向设备或其他任务发指令。不要在已有会话旁再启动同一个图。

```bash
source ../env.sh
export CODEX_HOOK=0 GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=file
tmux list-sessions -F '#S'
python -B tools/r39/audit_queue39.py
python -B tools/r39/audit_queue39.py --contents --strict --json
```

- 默认核对每个图的任务清单、父签收及时间顺序、代码、日志摘要、登记文件存在性、大小汇总、唯一输出和可对应的跨图输入。加 --contents 读取输入与输出字节并重算摘要。加 --strict 后还有待签收的图返回 3。有效图出现实际核验冲突返回 2。可在命令末尾加空格分隔的图名缩小范围。命令不改训练和 tmux。
- signed 表示本次核对项目均通过且已写完报告。running 表示无总报告但看到了运行器的文件锁。unfinished 表示有图未签收且这次没有看到锁。unconfirmed 表示不能查询内核锁。waiting 仅表示尚无该图，需对照上游会话。review 表示签收、版本或内容需要查证。即使 signed，仍要另看科学上的分母、负例和判据。--json 把初版 reveal、pilots 与对应失败列在历史字段，当前有效图为 reveal2、pilots2。
- 受控根下 r39/state 的图、逐项 JSON、图汇总与同名会话脚本的 .rc 分开。诊断日志在 r39/logs。复核以实际进程、文件锁、签收和输入指纹一起判断。旧失败的 .rc 不删除，也不把一次旧失败当作替代图的失败。运行中新增签收在下一次查看时计入。
- 会话依据上游退出成功和结果文件接续，轮询间隔只控制检查频度。训练、测量和汇总没有按日期或墙钟时间到期的命令。中断后先核对版本和失败日志。仍在跑的任务保持。修复后使用相同环境和原图命令，运行器跳过签收和摘要都相同的项。若源码或输入指纹确已变化，另记更正和新图，不能直接覆盖签收。

## 本轮实际衔接

|路径|依赖关系与重算入口|
|---|---|
|主干|sample、teacher 和 pilots2 后由 learning 训练 30 个模型再统一锁定。[训练命令](fit.md)。learning 的 31 是含末轮核验的作业数。|
|预报与控制|learning 之后 forecast 和 closed 独立推进。[预测](forecast.md) · [校准与闭环](loop.md)。closed 的 4 组选型、4 组复核、8 组控制使用各自父。|
|主动与方向|probe_inputs、先导和 forecast 后运行 active，等 closed 和 active 都完成才执行 active_scores。raydata 与 closed 后运行 rays。[补测](active.md) · [受约束搜索](ray_implementation.md)。|
|外矩与摩擦|lawdata 完成后，主干 joint 的每个种子各自到达就提取其特征。三组 forcefit 串接，每组内部并行。24 个通过后额外验训练恢复状态。lawtest 和 dualtree 等此锁，dualtotals 等 dualtree。[力学](law_fit.md) · [预报](law_eval.md) · [两次决策](dual_run.md) · [精度](dual_check.md)。|
|重复执行|closed 后运行 coupling 和 noisefloor，二者通过才运行 noisetotals。[条件和原策略](coupling_run.md)。|
|真实开发|arm39、omx、quiet、coverage 和新增的 freefit 使用不同数据或接续既有预测，freeeval 等末轮电流锁定。[六轴](arm_result.md) · [空载](quiet.md) · [跨日](coverage.md) · [交叉拟合](free_fit.md) · [评分](free_score.md)。这些是已有记录的离线回放。|

[北京时间 12 月 27 日 19:17 的截面](live_check.json)核对 30 个预期图，其中 15 个有完整签收。含两个运行图已经完成的部分，446 个有效任务、448 条已完成任务的图内依赖、1,305 件、6,465,087,108 字节、127 个可追到其他任务输出的显式输入。没有哈希冲突。原始 17 份失败作业回执保留。该表仅覆盖通用任务图，早期手工审查、源码核验、单台计时等另有各自回执，不能把图汇总当成所有工作量。

在受控空白临时目录用 `python -B tools/r39/check_audit39.py --scratch ../r39/work` 验证微型图。改动同长度输出、日志、上游时间以及缺少总报告均做了试验。只查元数据不能发现等长输出改写，完整摘要核对可以。真实 bank 图另行以 --strict --contents 核对 11 项与 171 件，退出为 0。运行中的 learning 和 freefit 在 --strict 下返回 3。
