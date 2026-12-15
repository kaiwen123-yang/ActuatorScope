% AS-010JV. Recompute the public factorial contrasts; no private files needed.
verifyJoint(fileparts(fileparts(mfilename('fullpath'))));
function verifyJoint(root)
    folder=fullfile(root,'results');
    read=@(tag) readtable(fullfile(folder,tag+".csv"), ...
        'TextType','string','VariableNamingRule','preserve');
    a=read("joint_score"); b=read("joint_score_cells"); c=read("joint_score_comparisons");
    p=read("joint_score_pairs"); r=read("joint_score_runs"); f=read("joint_score_factors");
    assert(isequal([height(a) height(b) height(c) height(p) height(r) height(f)], ...
        [16 384 72 18432 40 320]));
    same=@(t,m,v)t(t.model==m & t.view==v,:);
    for i=1:height(a)
        row=a(i,:);
        members=same(p,row.model,row.view);
        cells=same(b,row.model,row.view);
        runs=same(r,row.model,row.view);
        assert(height(members)==1152 && height(cells)==24 && height(runs)==row.seeds);
        assert(numel(unique(members.parent_id))==48);
        for key=["q_all","regret","q0","effect"]
            assert(abs(mean(members.(key))-row.(key))<1e-8);
            assert(abs(mean(runs.(key))-row.(key))<1e-8);
            assert(abs(mean(runs.(key+"_p95"))-row.(key+"_p95"))<1e-8);
            for k=1:24
                group=members.condition==cells.condition(k);
                assert(nnz(group)==48 && abs(mean(members.(key)(group))-cells.(key)(k))<1e-8);
            end
        end
    end
    for i=1:height(c)
        row=c(i,:);
        m=same(a,row.model,row.view); ref=same(a,row.reference,row.view);
        assert(abs(m.(row.metric)-ref.(row.metric)-row.delta)<1e-8);
    end
    for i=1:height(f)
        row=f(i,:); g=same(b,row.model,row.view);
        before=g.(row.factor)==row.initial; after=g.(row.factor)==row.changed;
        assert(nnz(before)==row.cells_per_level && nnz(after)==nnz(before));
        assert(abs(mean(g.(row.metric)(after))-mean(g.(row.metric)(before))-row.delta)<1e-8);
    end
    disp("PASS 18,432 pairs, 384 cells, 72 model and 320 factor contrasts")
    methods=["na","kernel","prior","joint","gray","gru","naid","refine"];
    labels={'原网络力矩适配','密集核对照','查询 · 固定参数','查询 · 联合估计','灰箱初值 + GN', ...
        'GRU + GN','官方编码器 + GN','分组查询 + GN'};
    fig=figure('Visible','off','Position',[30 30 1270 620]);
    guard=onCleanup(@()close(fig));
    theme(fig,'light');
    l=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
    font='Microsoft YaHei';
    title(l,'联合辨识的收益来自哪里？','FontName',font,'FontSize',19);
    subtitle(l,'48 个独立模拟父试验  ×  24 种组合  ×  两段预载历史  |  横线为整父重采样 95% 区间，横轴为对数刻度', ...
        'FontName',font,'FontSize',11);
    names=["九方案平均位置误差 (mrad)","选择损失 (mrad)"];
    keys=["q_all","regret"];
    colors=[.02 .41 .44;.79 .31 .04];
    for k=1:2
        key=keys(k);
        ax=nexttile(l); hold(ax,'on');
        assert(all(a.(key+"_lo")>0));
        lo=min(a.(key+"_lo"))*.78; hi=max(a.(key+"_hi"))*2.8;
        set(ax,'XScale','log','XLim',[lo hi],'YLim',[.5 8.5],'YDir','reverse',...
            'YTick',1:8,'YTickLabel',labels,'FontName',font,'FontSize',10,'Box','off', ...
            'XGrid','on','GridAlpha',.12);
        title(ax,names(k),'FontName',font,'FontSize',14);
        patch(ax,[lo hi hi lo],[7.55 7.55 8.45 8.45],[.93 .97 .96],'EdgeColor','none');
        yline(ax,2.5,':','Color',[.5 .56 .62]);
        yline(ax,4.5,':','Color',[.5 .56 .62]);
        h=gobjects(1,2);
        for j=1:2
            v=["nominal","stress"];
            for i=1:numel(methods)
                row=same(a,methods(i),v(j)); y=i+(j-1.5)*.32;
                x=row.(key); L=row.(key+"_lo"); R=row.(key+"_hi");
                plot(ax,[L R],[y y],'-','Color',colors(j,:),'LineWidth',1.65);
                h(j)=scatter(ax,x,y,37,colors(j,:),'filled');
                text(ax,R*1.08,y,sprintf('%.3g',x),'FontSize',10,'Color',colors(j,:)*.82);
            end
        end
        legend(ax,h,{'标称观测','通信与噪声压力'},'Location','southoutside', ...
            'Orientation','horizontal','Box','off','FontName',font);
    end
    path=fullfile(folder,'joint_comparison.png');
    if ~isfile(path)
        exportgraphics(fig,path,'Resolution',125,'BackgroundColor','white');
    end
end
