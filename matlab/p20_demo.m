function [traces,summary,fig] = p20_demo(saveTo)
%P20_DEMO Self-contained offline four-level MATLAB demo plus the rigid baseline.
% Call from the repository root: addpath('matlab'); [Y,T,F] = p20_demo;
% The synthetic waveforms below are not requests to send to real hardware.
arguments
    saveTo (1,1) string = ""
end
models=["L0","L1","L2","L3a","L3b","L4a","L4b","L4c"];
% Start every model at rest. Give all of them the same target and disturbance.
p=[28,.65,85,2.835,.006,210,.0006,3,1,0,.45,12,5000,.1,.04,1];
b=[160,.28,0,.25];
ms=0:439;
u=zeros(size(ms));
u(41:130)=.15;
u(131:220)=-.12;
u(221:310)=.22;
u(311:395)=-.23;
external=zeros(size(ms));
external(261:300)=.2;
traces=struct();
cases=cell(8,1);
for j=1:8
    model=models(j);
    cfg=p20_config(model,64);
    [~,y,d]=p20_sim(cfg,p,b,u,0,external);
    y=reshape(y,numel(ms),11);
    a=table(ms.',u.',external.',y(:,1),y(:,2),y(:,3),y(:,4),y(:,5), ...
        y(:,6),y(:,7),y(:,8),y(:,9),y(:,10),y(:,11), ...
        'VariableNames',{'tick_start_ms','reference_rad','load_Nm','q_end_rad', ...
        'iq_start_A','shaft_start_Nm','id_start_A','speed_end_rad_s', ...
        'drive_start_rad','motor_start_Nm','rise_end_K','voltage_peak_V', ...
        'request_Nm','issued_rad'});
    if ~cfg.foc
        a.voltage_peak_V(:)=NaN;
        a.id_start_A(:)=NaN;
    end
    traces.(model)=a;
    data=[1000*sqrt(mean((a.q_end_rad-u.').^2)),d(1),d(4),d(7),d(10),d(15),d(16)];
    if ~cfg.foc
        data(4:6)=NaN;
    end
    cases{j}=[table(model),array2table(data,'VariableNames', ...
        {'tracking_mrad','peak_current_A','peak_shaft_Nm','peak_voltage_V', ...
        'voltage_limit_fraction','energy_error_J','momentum_error_Nms'})];
end
summary=vertcat(cases{:});
if nargout>0 && nargout<3 && saveTo==""
    return
end
fig=figure('Visible','off','Color','white','Position',[100,100,1260,900], ...
    'Name','ActuatorScope P20 | MATLAB');
theme(fig,'light')
set(fig,'DefaultAxesFontName','Microsoft YaHei','DefaultTextFontName','Microsoft YaHei', ...
    'DefaultAxesFontSize',10,'DefaultLegendFontSize',9)
layout=tiledlayout(fig,3,2,'Padding','loose','TileSpacing','compact');
title(layout,'ActuatorScope   /   P20      单电机机电耦合仿真','FontSize',17)
subtitle(layout,'各模型使用相同位置指令及外载   ·   每毫秒 64 个 RK4 子步   ·   仿真示例，非实测')
colors=[.41 .46 .50; .25 .48 .70; .02 .46 .37; .76 .37 .13; .42 .27 .65; .78 .19 .28];
ids=["L0","L1","L2","L3b","L4a","L4c"];
panel=nexttile(layout);
hold(panel,'on')
stairs(panel,ms,u*1000,'--','Color',[.55 .55 .55],'LineWidth',1.2)
for j=1:6
    plot(panel,ms+1,1000*traces.(ids(j)).q_end_rad,'Color',colors(j,:),'LineWidth',1.2)
end
decorate(panel,'负载角位置','mrad')
legend(panel,["目标" ids],'Location','southoutside','Orientation','horizontal','NumColumns',7)
panel=nexttile(layout);
hold(panel,'on')
for j=[1 2 4 5 6]
    plot(panel,ms+1,1000*(traces.(ids(j)).q_end_rad-traces.L2.q_end_rad), ...
        'Color',colors(j,:),'LineWidth',1.2)
end
decorate(panel,'相对 L2 的位置差','mrad')
panel=nexttile(layout);
hold(panel,'on')
for j=[3 4 5 6]
    plot(panel,ms,traces.(ids(j)).iq_start_A,'Color',colors(j,:),'LineWidth',1.35)
end
decorate(panel,'转矩电流响应','Iq (A)')
panel=nexttile(layout);
hold(panel,'on')
plot(panel,ms,traces.L4c.motor_start_Nm,'Color',colors(3,:),'LineWidth',1.4)
plot(panel,ms,traces.L4c.shaft_start_Nm,'Color',colors(6,:),'LineWidth',1.4)
stairs(panel,ms,external,'k--','LineWidth',1.25)
decorate(panel,'L4c 驱动、传动轴与外载力矩','N m')
legend(panel,{'驱动','末级传动轴','外载'},'Location','southoutside','Orientation','horizontal')
panel=nexttile(layout);
hold(panel,'on')
plot(panel,ms+1,traces.L4a.speed_end_rad_s,'Color',colors(5,:),'LineWidth',1.4)
plot(panel,ms+1,traces.L4c.speed_end_rad_s,'Color',colors(6,:),'LineWidth',1.4)
decorate(panel,'负载角速度  /  双惯量与三惯量 FOC','rad/s')
panel=nexttile(layout);
hold(panel,'on')
plot(panel,ms,traces.L4a.voltage_peak_V,'Color',colors(5,:),'LineWidth',1.4)
plot(panel,ms,traces.L4c.voltage_peak_V,'Color',colors(6,:),'LineWidth',1.4)
yline(panel,24/sqrt(3),'--','Vdc / sqrt(3)','Color',[.3 .3 .3])
ylim(panel,[0,16])
decorate(panel,'24 V 母线下的施加电压矢量峰值','V')
if saveTo~=""
    exportgraphics(fig,saveTo,'Resolution',125)
else
    fig.Visible='on';
end
end

function decorate(panel,label,unit)
title(panel,label,'FontWeight','bold')
ylabel(panel,unit)
xlabel(panel,'时间 (ms)')
xlim(panel,[0 440])
grid(panel,'on')
panel.Color='white';
panel.XColor=[.15 .23 .30];
panel.YColor=panel.XColor;
panel.GridAlpha=.14;
panel.Box='off';
end
