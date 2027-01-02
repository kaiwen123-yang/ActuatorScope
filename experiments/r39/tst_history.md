# 七次公开发布的恢复核验

AS-R39TSR1 · [348 个公开附件的清单](tst_releases.csv) · [只读校验](../../tools/r39/tst_history.py) · [代码与极早期事件](ta_review.md) · [本轮空间回收](tst_storage.md)

在 D57 逐个核对公开附件的 ID、名称、大小、已上传状态和 SHA-256。总计 58,293,214,408 字节。另选 13 件共 274,767,830 字节，直接从 GitHub 回读至内存。核对每件大小和哈希，再按归档类型检查 CRC、解压或文本解析。未在个人电脑留下研究副本。

|公开发布|附件数|远端总字节|本轮实际读回|
|---|---:|---:|---|
|[P15 历史仿真](https://github.com/kaiwen123-yang/ActuatorScope/releases/tag/d57-history-20261221)|3|186,534,461|三包 ZIP 全部，138、244、244 个成员|
|[D54 归档](https://github.com/kaiwen123-yang/ActuatorScope/releases/tag/d54-archive-20261224)|1|2,456,778|整包 ZIP，193 个成员|
|[R36 回执](https://github.com/kaiwen123-yang/ActuatorScope/releases/tag/d57-archive-20261224)|2|4,014,317|P1S、P1T 各 21 个 ZIP 成员|
|[R38 索引](https://github.com/kaiwen123-yang/ActuatorScope/releases/tag/d57-check-20261227)|1|261,914|Gzip 解压含表头 5,644 行|
|[R39 索引](https://github.com/kaiwen123-yang/ActuatorScope/releases/tag/d57-verified-20261228)|1|1,919,815|Gzip 解压含表头 20,243 行|
|[历史派生量](https://github.com/kaiwen123-yang/ActuatorScope/releases/tag/d57-history-20261228)|169|44,602,802,586|完成清单、两个恢复脚本和总索引共四件。另对齐 165 个归档的 6,960 条原路径记录|
|[预测分卷](https://github.com/kaiwen123-yang/ActuatorScope/releases/tag/d57-history-20270101)|171|13,495,224,537|所有分卷同上传回执逐项比对，合计 960 条列表记录。读回首卷，10 个普通文件，9 个登记结果的大小及哈希都在其中|

前六个历史 ZIP 的完整性检查不等于用其训练重现原论文。两个注册结果索引仅保存路径和摘要。165 份历史分卷按总索引与完成清单核对，未逐包解压。其余 170 个预测分卷也未在本轮重新恢复。前一轮单独维护已经核销的旧归档不重复发布。受控资料、权重与凭据不进入公开表。

## 重验方式

首次请求有 6 件因传输超时未完成，保留失败记录。直连重试完成 D54，其余在连接不稳时用同一 GitHub 官方地址逐段取得，检查每段 HTTP 206 与起止偏移。拼接后只有整件摘要与远端匹配才计入通过。未运行下载的恢复程序，未将归档内容写入运行目录。

`python -B tools/r39/tst_history.py` 可检查固定表的结构、数量和上面记录的样本总字节。D57 启用官方入口并具有仓库访问时，`python -B tools/r39/tst_history.py --live` 对照 GitHub 现有公开附件元数据。两条命令都不会自动下载大附件。原受控存储的额外校验函数 `index_evidence` 接收历史就绪清单目录、预测回执目录和远端清单。恢复早期结果时先取其对应分卷再核对原始记录，不能把摘要表当作数据本体。
