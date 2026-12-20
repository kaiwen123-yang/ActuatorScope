# AS-P17C　控制器冻结与复算顺序

[事前登记](p17_protocol.md) · [驱动拟合](../../tools/deploy/p17_drive.cpp) · [闭环与重演](../../tools/p17_drive.py) · [分层诊断](p17_lag.md)

## 七个配对策略

同一个 [GN4 观察器](../../tools/deploy/p13_core.cpp) 从前 200 个已到达的槽位挑选四个初值。真实模拟切点在 240，最后 40 个槽位已经收到，因此无计算截止时可用于再辨识。原控制器在 200 槽拟合后推进至 240，首拍用最近 17 槽更新权重。full 等在同一初值上直接用 240 槽做连续拟合并更新先验。两者都只读切点前的数据。随后每拍只更新已选指令产生的状态与收到的测量。沿用缺包掩码、已知源时间或未知时 2 ms 近似。

|策略|拟合槽数|增加的辨识|规划代价时窗|
|---|---:|---|---|
|gn4|200|无|滚动 200 ms，末值延伸|
|finite|200|无|只算距首段起点 200 ms 内尚未执行的部分|
|full|240|无|滚动|
|local|240|连续邻域 108 案后再拟合|滚动|
|grid|240|四项联合 108 案后再拟合|滚动|
|grid_finite|240|同 grid|剩余|
|grid200|200|同 grid|滚动|

每个世界的基础拟合为 6 轮阻尼 Gauss–Newton。以当时获得的角度与电流分别除以 0.0006 rad 与 0.08 A 对应尺度，对有效残差使用平滑稳健损失。离散搜索联合枚举 1–4 ms 内部延迟、三档低通增益、三档参考速度和三档参考加速度，用原始指令从历史起点重演。保留当前解，严格降低残差才替换。local 将同样的 108 次重演用于九个连续坐标各六种步长和两个方向。两路均再执行 6 轮连续优化，滤波增益可离开离散档。离散搜索的先验是已知模拟档位，真实固件未必如此。

每世界各比较当前值和 108 个提议，四世界共 436 次历史重演，另有第二轮连续拟合。grid 和 local 的历史长度、重演次数、后端与迭代上限相同，裁剪及提前停止可能使有效搜索不同。gn4 没有这部分开销。七组均用每拍四世界 × 49 案原次序，17 ms 后重新规划，末拍执行 13 ms。finite 仅改变归约窗口，保留完整展开。控制代价是世界 RMS 的加权平均。另测世界均值轨迹的 49 案位置误差，以及各案相对零号案的全窗增量误差，后者不含零号本身，不等于旧报告单独截取的生效后误差。

## 实施

D57，CPU Linux，Python 3.11.18、NumPy 1.26.4、JAX 0.5.3、g++ 11.4。源码按 SHA-256 签收，所有模拟均从脚本生成。先导各 8 父，逐条核对原 GN4 与独立重积分。分片成本约 42 秒，选定偏移组完整 256 父，先做前 32 父核对成本，所有结果分开。为防止重复单片写入，同一批次只启动一套分片。中断可用相同命令续接，已完成分片必须与配置和摘要一致。从干净副本在仓库根目录运行，SIM 为上述解释器。

~~~bash
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE AS_THREADS=1
"$SIM" -Bu tools/p17_drive.py p16 p15 --limit 8
run_p17 () {
    local pids=() rc=0 i pid
    for i in {0..15}
    do
        nice -n 8 "$SIM" -Bu tools/p17_drive.py "$@" --jobs 16 --worker "$i" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    return "$rc"
}
run_p17 p16 p15 validation && "$SIM" -Bu tools/p17_drive.py p16 p15 validation --collect
run_p17 nominal inertia friction both --limit 32 && run_p17 nominal inertia friction both
"$SIM" -Bu tools/p17_drive.py nominal inertia friction both --collect
~~~

## 追加可辨识性对照

在旧根各 8 父试跑之后增加独立的监督辨识检查。主控制比较保持不变。用 15121901 原 1,024 个训练父的已发指令、角度、速度、电流与时序标记拟合四项机制。以仅用可见历史的线性岭回归、普通 Transformer、GRU、时间卷积为对照，检查加入指令和电流差分的影响。先锁权重，再在已指定的 16000102 与 16000105 开发父按同样顺序评分。真实参数仅用于离线监督与事后统计。识别率单独报告，不能当作闭环收益。
