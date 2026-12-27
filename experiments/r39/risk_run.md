# 保留原时相与后缀，重新学习准备动作的后继风险

AS-R39AB17 · [预先口径](risk_protocol.md) · [物理预报和真实执行](../../tools/r39/risk_data39.py) · [风险估价器](../../tools/r39/risk_learn39.py)

## 历史重放

先用 AB14 已公开检查组的第一组 512 个父回归。所有到令前状态、后果预报、首选和四条件应答与原结果逐值一致。各条件再取三个父算全体后缀，代价也逐值一致。[原程序复核](risk_policy_pilot.json)。对 AB14 的全部 4,096 父，按两方向各自的两个真实载荷臂重构七个准备对应的读包和屏蔽选择。重新抽出原主动与直接各路径的五个主指标，在每条父记录上按原表核验。用于标注的“全部不可行”不超过任何实际动作的增负担事件率。

## 新估价器

每次选择只读自己的已发历史及预测。按候选给出两类读包权限各五项估计 Q、G、D、H、U，以及两种权限共用的后继不可行率。完整版本有 924 个输入，含候选机电预报、作用差、预报余量与原估价。简化版只留前 83 项，包括末六拍命令和回包、预报初始状态、可用目标形状和准备指令。输入中不含真实变化时间或真实负担。两版保持网络容量、初始化与批序不变。

训练层宽 192、128，48 轮，每批 64 父，三个种子。损失包含点误差、同一父内各准备相对不动作的误差、读包和屏蔽的差及其随动作的变化、事件和后继不可行的概率损失。总计 18,432 步，末轮与续点逐参数核对。[短程复现](risk_fit_pilot.json) · [训练登记](risk_training.json) · [曲线](risk_epochs.csv) · [末轮](risk_fitted.json)

## 独立标定前的状态

|任务|签收|产物|
|---|---:|---|
|[原预测重演](riskpreview_graph.json)|13/13|[2,048 个标定父和 4,096 个检查父的首端预测](risk_preview.json)|
|[开发标定物理后果](riskcalibration_graph.json)|21/21|[2,048 × 4 条件 × 476，3,899,392 次候选执行](risk_development.json)|
|[监督、拟合及未来预报](riskpredict_graph.json)|28/28|[两种新估价器对后续分组的预测锁](risk_expected.json)|

此步尚未按 48 套参数选取策略，检查父只有前缀开始前的预报。复算须先具备 AB14 全部已验材料和 E5 的新输入。

```bash
set -e
python -B tools/r39/risk_data39.py pilot
python -B tools/r39/risk_data39.py queue preview
python -B tools/r39/risk_data39.py queue calibration
python -B tools/r39/risk_learn39.py pilot
python -B tools/r39/risk_learn39.py queue
```

每步 queue 可另加 --check。calibration 和新估价器学习使用不同后果，二者均在 preview 签收后允许并行。
