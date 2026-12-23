# A 的持续证据规则　独立复核

[事前约定](p1r_support.md) · [数值与曲线](p1r_support_results.json)

每组 512 个独立父。负载作用差 RMS 为 mrad，静置组用预压的作用差之差。早晚切点均以命令起点为准。各网络均用原来的 16 轮训练和三个种子，变更的是 A 对假设的权重规则。物理列是没有神经修正的相应参考。

|分组|原物理均值|新物理均值|固定标定|原 B|新 B|原 GRU|新 GRU|零差|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|normal_final|2.6657|2.6317|2.6509|1.9288|1.8927|1.7499|1.7404|—|
|heavy_final|4.2549|4.2540|4.2529|1.4247|1.4152|1.2761|1.2585|—|
|far_final|4.7458|4.6807|4.6688|1.9743|1.9795|1.8199|1.8228|—|
|up_early|12.4412|14.9828|21.2856|4.8222|5.0126|4.8743|4.8799|—|
|up_late|2.9842|3.1365|20.9004|2.1282|2.2339|1.9614|2.0341|—|
|down_early|8.9400|10.2749|15.7114|4.8696|5.0248|4.7506|4.7816|—|
|down_late|5.7255|6.0754|15.5495|2.4253|2.4995|2.0799|2.1607|—|
|rest24_preload|0.9966|0.6984|0.6905|0.7219|0.5606|0.6304|0.5113|0.6654|
|rest60_preload|0.4387|0.1545|0.1545|0.5100|0.2973|0.5353|0.3597|0.1807|
|exact_final|1.0487|1.0460|1.0460|1.0643|1.0627|1.0700|1.0665|—|

预设 36 项中有 19 项校正下界为正。对手减新 B，正下界支持新 B。

|分组|对照|增益|下界|退步父|
|---|---:|---:|---:|---:|
|normal_final|after_gru|-0.1523|-0.2232|334|
|normal_final|before_joint|0.0361|-0.0005|253|
|normal_final|fixedphys|0.7581|0.5584|128|
|normal_final|prior|0.7390|0.5425|129|
|heavy_final|after_gru|-0.1566|-0.2200|359|
|heavy_final|before_joint|0.0096|-0.0505|262|
|heavy_final|fixedphys|2.8377|2.4690|12|
|heavy_final|prior|2.8388|2.4690|11|
|far_final|after_gru|-0.1567|-0.2455|324|
|far_final|before_joint|-0.0052|-0.0550|240|
|far_final|fixedphys|2.6893|2.2453|49|
|far_final|prior|2.7012|2.2585|49|
|up_early|after_gru|-0.1327|-0.3783|302|
|up_early|before_joint|-0.1904|-0.3516|274|
|up_early|fixedphys|16.2730|14.8839|16|
|up_early|prior|9.9702|8.4470|70|
|up_late|after_gru|-0.1998|-0.3029|317|
|up_late|before_joint|-0.1057|-0.2045|296|
|up_late|fixedphys|18.6665|17.3605|0|
|up_late|prior|0.9026|0.6097|145|
|down_early|after_gru|-0.2432|-0.4367|302|
|down_early|before_joint|-0.1552|-0.3089|293|
|down_early|fixedphys|10.6867|9.6282|18|
|down_early|prior|5.2502|4.4201|44|
|down_late|after_gru|-0.3388|-0.4541|352|
|down_late|before_joint|-0.0742|-0.1613|286|
|down_late|fixedphys|13.0501|12.0523|1|
|down_late|prior|3.5760|3.1427|23|
|rest24_preload|after_gru|-0.0493|-0.0958|297|
|rest24_preload|before_joint|0.1613|0.0992|181|
|rest24_preload|fixedphys|0.1299|0.0310|287|
|rest24_preload|prior|0.1377|0.0418|286|
|rest60_preload|after_gru|0.0624|0.0157|166|
|rest60_preload|before_joint|0.2126|0.1530|91|
|rest60_preload|fixedphys|-0.1429|-0.1832|434|
|rest60_preload|prior|-0.1429|-0.1832|434|
