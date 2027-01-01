# U 轮复算、时间与失效记录

AS-R39UZ1 · 2027-01-02 · [科学结论](uz_summary.md) · [上游 V 轮](vz_runbook.md)

## 只用公开仓库

使用 Python 3.11 以上版本，保持断言启用。在此提交的根目录执行以下命令。无需访问设备、下载原始试验或读取私有训练参数。

```bash
python -B tools/r39/uz_replay.py plan
python -B tools/r39/uz_check.py
```

文件摘要采用 LF 统一换行。[索引](uz_index.csv)覆盖本轮程序、图像、说明和结果。三份清单不包含自身摘要。公开复查包括语法、链接、表格分母、重复条件与独立装置分组、发令误差替换、完整与高增负、成对检验、单轴信息差、求解和时间重放。图形使用既有绘图依赖，运行 `python -B tools/r39/uz_plot.py causes preview`、`controls preview` 或 `trade preview`，输出 PNG 的 Base64。仅在无同名文件的新绘图区使用 write。

## 受控结果完整性

D57 选择本轮已准备工作区域，保持原先的 CODE、RUN、MuJoCo、CUDA、PyTorch、SciPy、C++ 编译器和仿真输入。原始动作、训练标签及大权重不进入公开仓库。

```bash
source ../env.sh
export CODEX_HOOK=0
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
python -B tools/r39/uz_check.py --private
```

[37 张成功图](uz_graphs.csv)与[30 条成功队列](uz_queues.csv)覆盖 2,221 个成功作业和 4,881 项输出，合计 1,943,017,369 字节。私有检查逐项读取原始命令、输入摘要、输出摘要、退出状态及节点和队列依赖。全部新发布的数值 CSV 和 JSON 都应能在成功回执中找到对应内容。项目校验记录用于保证可追溯性，不是第三方签名。

## 在隔离的受控区域重新计算

从已有 [V](vz_runbook.md)、[Y](yz_runbook.md) 及其上游的有效回执开始。按项目路径准备新的受控运行区。检查 RUN、CODE 和上层的 env.sh 指向这个新区域，且所有 U 图均不存在。在上面的环境设置后使用

```bash
python -B tools/r39/uz_replay.py start
```

程序登记 20 组独立 tmux 会话及等待关系，先核对上游签收状态，再自动放行。每批最多 25 个 CPU 配额，GPU 训练按实际工作和空闲量排队。计时任务单独运行，后台无固定终止时刻。用 `tmux ls` 或 `python -B tools/r39/uc_queue.py status cleanu00` 检查，末组 cleanu19。结束后运行 `python -B tools/r39/uz_replay.py verify`。重新计算需以自身的新回执为准。不要用新记录替代原时钟数据。已核验原完整运行和干净链的依赖顺序，未再执行一遍所有训练。

## 失效与更正

- urall 在 5 个系统检测到额外逆向试步重新限幅时的浮点舍入，139 个已完成分块均未计入成绩。urverified 精确保留 5 拍已承诺命令后重跑 144 父。[更正记录](ur_results.md)给出原偏差、完整分母和检查结果。
- uyclock 第一次试运行回调名冲突，无有效输出。uywindow 明确引用控制器求解函数并重新运行。公开 uy 表格只来自后者。[时钟证据](uy_results.md)包括原 275 ms 成绩。两张旧图保留源码用于追溯，不进入复算主链。私有检查要求对应错误与非零退出记录仍在。
- 475 注册解的有限方向有数值迭代上限。ugsolve 在受影响条件重算，uggrade 补跑 298 条，结果在[原始主成绩](ue_results.md)下方单列。复验不能覆盖最初结果。
- 461 的原配对轨迹首先只执行拒绝试步的两端。ukall 由同一工作点补齐所有拒绝动作，ukfit 与 uktest 用同一父切分，umplan 与 umact 给出回到 475 后的受控差异。
- 项目发布以 D57 受控目录的稀疏 Git 索引与已核验基准树比较。未下载的历史文件不作删除处理。不在个人电脑生成副本，不向公开仓库传递实际训练轨迹或权重。
