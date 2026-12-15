% AS-011OV. From repository root: run('matlab/plot_orth.m')
% Uses only public means and intervals. No raw data or prediction caches.
plotOrth(fileparts(fileparts(mfilename('fullpath'))));

function plotOrth(root)
folder=fullfile(root,'results');
read=@(name)readtable(fullfile(folder,name+".csv"),'TextType','string', ...
    'VariableNamingRule','preserve');
a=read("orth_score"); b=read("fb_score");
seen=a(a.view=="nominal" & a.group=="seen",:);
novel=a(a.view=="nominal" & a.group=="novel",:);
closed=b(b.view=="nominal" & b.group=="pred" & b.subset=="novel",:);
models=["wide2","wide6","old","orth","decision","both","muonly","gru","naid"];
labels=["扩展灰箱 · 2 步","扩展灰箱 · 6 步","原学习求解器","仅正交","仅决策损失", ...
    "正交 + 决策","仅保护摩擦 + 决策","GRU + 同求解头","官方编码器 + 同求解头"];
tables={seen,novel,novel,closed};
keys=["friction_mae","q_all","regret","tracking"];
titles=["A   同机理  |  摩擦倍率 MAE","B   未见机理  |  九案位置 RMSE", ...
    "C   未见机理  |  九选一损失","D   未见机理  |  闭环实际跟踪 RMSE"];
units=["无量纲","mrad","mrad","mrad"];
formats=["%.4f","%.3f","%.5f","%.4f"];
limits=[.11 .211;1.3 4.95;0 .029;64 64.5];
ticks={.12:.02:.18,1.5:.5:4,0:.005:.02,64:.1:64.5};
font='Microsoft YaHei'; ink=[.07 .16 .24]; blue=[.15 .34 .49];
orange=[.75 .29 .07]; teal=[.00 .42 .36];
fig=figure('Visible','off','Position',[50 50 1580 1040]);
guard=onCleanup(@()close(fig));
theme(fig,'light'); set(fig,'Color','w');
tile=tiledlayout(fig,2,2,'TileSpacing','loose','Padding','loose');
title(tile,'单轴模拟  |  摩擦辨识、预案选择与闭环跟踪','FontName',font, ...
    'FontSize',23,'Color',ink,'FontWeight','bold');
subtitle(tile,'标称回传、无额外预标定  ·  48 个独立父试验  ·  四项均越低越好  ·  A–C 横线为整父重采样 95% 区间，D 为各方法所选增益的实况模拟均值', ...
    'FontName',font,'FontSize',13,'Color',blue);
for panel=1:4
    x=tables{panel}; field=keys(panel);
    assert(numel(unique(x.model))==height(x));
    [ok,ix]=ismember(models,x.model); assert(all(ok));
    x=x(ix,:); values=x.(field);
    assert(all(x.parents==48) && all(isfinite(values)));
    ax=nexttile(tile); hold(ax,'on');
    set(ax,'XLim',limits(panel,:),'YLim',[.4 9.6],'YDir','reverse', ...
        'YTick',1:9,'YTickLabel',labels,'XTick',ticks{panel},'Box','off', ...
        'XGrid','on','GridAlpha',.13,'TickLength',[0 0],'FontName',font, ...
        'FontSize',11,'XColor',ink,'YColor',ink,'TickLabelInterpreter','none');
    title(ax,titles(panel)+"  ("+units(panel)+")",'FontName',font,'Color',ink,'FontSize',15);
    for k=[6 7]
        bg=[1 .953 .916]; if k==7, bg=[.902 .964 .95]; end
        patch(ax,limits(panel,[1 2 2 1]),k+[-.47 -.47 .47 .47],bg,'EdgeColor','none');
    end
    for k=[2 7], yline(ax,k+.5,':','Color',[.6 .68 .74]); end
    if panel<4
        low=x.(field+"_lo"); high=x.(field+"_hi");
        assert(all(low>=limits(panel,1) & high<=limits(panel,2) & low<=high));
        txt=limits(panel,2)-.02*diff(limits(panel,:));
    else
        fixed=x.fixed075(1);
        assert(all(x.fixed075==fixed) && fixed<limits(panel,2) && fixed>max(values));
        assert(max(abs(values-x.oracle-x.regret))<1e-8);
        xline(ax,fixed,'--','Color',orange,'LineWidth',1.8);
        text(ax,fixed-.011,1.25,sprintf('固定增益 0.75\n%.4f mrad',fixed), ...
            'HorizontalAlignment','right','Color',orange,'FontName',font, ...
            'FontSize',11,'FontWeight','bold');
        txt=64.152;
        xtickformat(ax,'%.1f');
    end
    for k=1:9
        color=blue; wt='normal';
        if k==6, color=orange; wt='bold'; elseif k==7, color=teal; wt='bold'; end
        if panel<4
            plot(ax,[low(k) high(k)],[k k],'-','LineWidth',1.8,'Color',color);
            plot(ax,[low(k) high(k)],[k k],'|','MarkerSize',7,'Color',color);
        end
        plot(ax,values(k),k,'o','MarkerFaceColor',color,'MarkerSize',8,'MarkerEdgeColor','w');
        text(ax,txt,k,sprintf(formats(panel),values(k)),'Color',color,'FontName',font, ...
            'FontSize',11,'FontWeight',wt,'HorizontalAlignment','right');
    end
end
file=fullfile(folder,'orth_results.png');
exportgraphics(fig,file,'Resolution',144,'BackgroundColor','white');
info=imfinfo(file);
assert(info.Width>1800 && info.Height>1200);
fprintf('Checked 9 shared models x 4 measures. Fixed gain %.4f mrad. PNG %d x %d.\n', ...
    fixed,info.Width,info.Height);
end
