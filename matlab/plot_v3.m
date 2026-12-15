% Simulated development comparison only. No raw trajectory access.
showComparison(fileparts(fileparts(mfilename('fullpath'))));

function showComparison(root)
    d=fullfile(root,'results');
    output=fullfile(d,'continuous_summary.png');
    if isfile(output), return; end
    a=readtable(fullfile(d,'current_robust.csv'),'TextType','string');
    b=readtable(fullfile(d,'multiscale_models.csv'),'TextType','string');
    c=readtable(fullfile(d,'joint_warm_summary.csv'),'TextType','string');
    profiles=["nominal","stress"];
    targets=["angle_rad","torque_Nm"];
    fig=figure('Visible','off','Position',[40 40 1140 500]);
    guard=onCleanup(@()close(fig));
    theme(fig,'light')
    layout=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
    title(layout,'运动与静止起步  |  换向后 200 ms 的预测误差', ...
        'FontName','Microsoft YaHei','FontSize',18,'Color',[.08 .17 .24]);
    subtitle(layout,'96 个模拟父试验，静止与运动各 96 对  ·  越小越好  ·  物理方法额外知道方程与大部分常数', ...
        'FontName','Microsoft YaHei','FontSize',11);
    labels={'物理回代 + 运动先验','混合训练 + 电流','混合训练，未用电流','多尺度注意力 + 电流','短窗注意力 + 电流'};
    for k=1:2
        score=zeros(5,2);
        for j=1:2
            x=a(a.profile==profiles(j) & a.motion=="all" & a.target==targets(k),:);
            y=b(b.profile==profiles(j) & b.motion=="all" & b.target==targets(k) & b.current==1,:);
            z=c(c.history_ms==50 & c.mode==profiles(j) & c.channels=="angle_current" & ...
                c.group=="overall" & c.method=="motion_prior" & c.start=="all",:);
            assert(height(z)==1 && z.pairs==192);
            if k==1, physical=mean(z.mean_q_rad); else, physical=mean(z.mean_tau_Nm); end
            score(:,j)=1000*[physical; x.rmse200(x.features=="full");x.rmse200(x.features=="base"); ...
                y.rmse200(y.history==200); y.rmse200(y.history==50)];
        end
        ax=nexttile(layout);
        h=barh(ax,score,'EdgeColor','none','BarWidth',.82);
        h(1).FaceColor=[.03 .42 .45]; h(2).FaceColor=[.85 .43 .10];
        set(ax,'YDir','reverse','YTick',1:5,'YTickLabel',labels,'FontName','Microsoft YaHei', ...
            'FontSize',10,'Box','off','XGrid','on','GridAlpha',.08);
        if k==1
            title(ax,'负载角   (mrad)','FontName','Microsoft YaHei','FontSize',14);
            xlim(ax,[0 10.5]); fmt='%.2f';
        else
            title(ax,'传动轴转矩   (mN·m)','FontName','Microsoft YaHei','FontSize',14);
            xlim(ax,[0 140]); fmt='%.1f';
        end
        yline(ax,1.5,':','Color',[.5 .55 .65]);
        for g=1:2
            for i=1:5
                text(ax,h(g).YEndPoints(i)+.012*max(xlim(ax)),h(g).XEndPoints(i), ...
                    sprintf(fmt,score(i,g)),'FontSize',10,'Color',[.07 .16 .26]);
            end
        end
        legend(ax,h,{'标称观测','通信与噪声压力'},'Location','southoutside', ...
            'Orientation','horizontal','FontName','Microsoft YaHei','Box','off');
    end
    exportgraphics(fig,output,'Resolution',135,'BackgroundColor','white');
end
