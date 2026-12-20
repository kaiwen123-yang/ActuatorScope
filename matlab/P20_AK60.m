%% ActuatorScope | 单电机机电耦合仿真
% 在 MATLAB 中打开本文件并点击“运行”。只在内存中仿真，不连接任何设备。
% 示例不需要 P19 大数据集。命令不是实机运动轨迹。
% Y.L1 为线性双惯量，Y.L2 为非线性双惯量，Y.L3a/b 为两档中间惯量。
% Y.L4a/b 分别为 24/48 V 双惯量 FOC，Y.L4c 为 24 V 三惯量 FOC。
% Y.L0 是刚性单惯量对照。每个字段都是 440 行带时间和单位的 table。
p20Folder=fileparts(mfilename("fullpath"));
addpath(p20Folder)
[Y,T,p20Figure]=p20_demo();
disp("当前 440 ms 示例。各模型对相同命令运行，差值只说明模型敏感性。")
disp(T)

%% 查看已完成的全量对照与 AK60 可观测量标注
p20Results=fullfile(p20Folder,"..","results");
p20_verify(p20Results)
p20Overview=readtable(fullfile(p20Results,"p20_summary.csv"),"TextType","string");
p20Overview=p20Overview(p20Overview.task==0,:);
disp("256 个开发父组。下列数值是与 L2 的配对响应差。")
disp(p20Overview(:,["model","dq_median_mrad","dq95_mrad", ...
    "di_median_A","dtau_median_Nm","voltage_limited"]))
p20Channels=readtable(fullfile(p20Folder,"..","experiments","phase1", ...
    "p20_ak60_channels.csv"),"TextType","string","Encoding","UTF-8");
assert(height(p20Channels)==28)
disp("变量 p20Channels 包含 28 项规格、信号来源以及实测状态。")
disp("体现在同一个动态回路中的电流、电磁转矩、末级轴矩和负载角度可在 Y.L4c 查看。")
% 全量重新运行另用 p20_all(root,work,out)，说明见 docs/31_MATLAB单电机仿真交付.md。
