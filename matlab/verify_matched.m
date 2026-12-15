% AS-010W. Validate parent, run, and clock contrasts from public CSV only.
verifyPublicResults(fileparts(fileparts(mfilename('fullpath'))));
function verifyPublicResults(root)
    d=fullfile(root,'results');
    files=["matched_score_cal","matched_score_confirm","matched_held_cal", ...
        "matched_held_confirm","previous_score","transfer_score"];
    models=["direct","residual","paired","kernel","kn","nk","kr"];
    metrics=["q0","q_all","effect","regret"];
    take=@(t,m,v)t(t.model==m & t.view==v,:);
    chart=zeros(numel(models),2,2);
    for p=1:numel(files)
        name=files(p);
        rd=@(suffix)readtable(fullfile(d,name+suffix+".csv"),'TextType','string', ...
            'VariableNamingRule','preserve');
        s=rd(""); r=rd("_runs"); a=rd("_parents"); c=rd("_comparisons"); f=rd("_checks");
        assert(height(s)==48 && height(c)==192 && height(r)==120 && height(f)==20);
        assert(all(f.max_prefix_rad<1e-6) && all(s.fixed=="small-"));
        for ix=1:height(s)
            row=s(ix,:);
            groups=take(a,row.model,row.view);
            runs=take(r,row.model,row.view);
            if row.domain~="all"
                groups=groups(groups.domain==row.domain,:);
            end
            runs=runs(runs.domain==row.domain,:);
            assert(numel(unique(groups.parent_id))==row.parents && height(groups)==row.parents);
            assert(height(runs)==row.seeds);
            for m=metrics
                assert(abs(mean(groups.(m))-row.(m))<1e-8 && abs(mean(runs.(m))-row.(m))<1e-8);
                assert(abs(mean(runs.(m+"_p95"))-row.(m+"_p95"))<1e-8);
            end
        end
        for ix=1:height(c)
            row=c(ix,:);
            x=take(a,row.model,row.view); y=take(a,row.reference,row.view);
            assert(isequal(x.parent_id,y.parent_id));
            delta=x.(row.metric)-y.(row.metric);
            if row.domain~="all", delta=delta(x.domain==row.domain); end
            assert(abs(mean(delta)-row.delta)<1e-8 && sum(delta < -1e-9)==row.parents_better);
        end
        if p>=5
            for k=1:numel(models)
                b=take(s,models(k),"nominal");
                chart(k,:,p-4)=b{b.domain=="all",{'q_all','regret'}};
            end
        end
        fprintf('%s PASS: %d parent records, 48 groups, 192 contrasts.\n',name,height(a));
    end
    before=readtable(fullfile(d,'previous_score_parents.csv'),'TextType','string');
    after=readtable(fullfile(d,'transfer_score_parents.csv'),'TextType','string');
    keys={'parent_id','view','domain','model'};
    assert(isequal(before(:,keys),after(:,keys)));
    tab=readtable(fullfile(d,'transfer_clocks.csv'),'TextType','string');
    assert(height(tab)==192);
    for ix=1:height(tab)
        r=tab(ix,:);
        ix2=before.view==r.view & before.model==r.model;
        if r.domain~="all", ix2=ix2 & before.domain==r.domain; end
        delta=after.(r.metric)(ix2)-before.(r.metric)(ix2);
        assert(abs(mean(delta)-r.delta)<1e-8 && sum(delta < -1e-9)==r.improved);
    end
    fprintf('Label-clock contrasts PASS.\n');
    fig=figure('Visible','off','Position',[20 20 1240 545]);
    guard=onCleanup(@()close(fig));
    theme(fig,'light');
    l=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
    font='Microsoft YaHei';
    title(l,'统一按 17 ms 执行时，改变训练标签能否改善选择？','FontName',font,'FontSize',18);
    subtitle(l,'另取 96 个模拟父试验  ·  标称观测  ·  相同九种候选  ·  误差与选择损失均为 mrad，越低越好', ...
        'FontName',font,'FontSize',11);
    labels={'直接力矩 D','带驱动先验 R','加差分损失 N','因果核 K','核原案 + N 差分','N 原案 + 核差分','核原案 + R 差分'};
    titles=["九条轨迹的平均位置误差","选择损失 · 相对事后最佳"];
    colors=[.36 .48 .61;.01 .43 .4];
    for k=1:2
        ax=nexttile(l); hold(ax,'on');
        vals=squeeze(chart(:,k,:));
        spread=max(vals,[],'all')-min(vals,[],'all');
        lo=min(vals,[],'all')-.30*spread;
        hi=max(vals,[],'all')+.30*spread;
        set(ax,'YDir','reverse','YTick',1:7,'YTickLabel',labels,'FontName',font,'FontSize',10, ...
            'XGrid','on','GridAlpha',.1,'Box','off','YLim',[.5,7.5],'XLim',[lo hi]);
        patch(ax,[lo hi hi lo],[4.56 4.56 5.44 5.44],[.94 .97 .94],'EdgeColor','none');
        title(ax,titles(k),'FontName',font,'FontSize',13);
        for i=1:7
            plot(ax,vals(i,:),[i i],'-','LineWidth',1.7,'Color',[.74 .79 .82]);
        end
        h=gobjects(1,2);
        for g=1:2
            h(g)=scatter(ax,vals(:,g),1:7,50,colors(g,:),'filled');
            for i=1:7
                direction=2*(vals(i,g)>vals(i,3-g))-1;
                align='right'; if direction>0, align='left'; end
                text(ax,vals(i,g)+direction*.03*spread,i,sprintf('%.3f',vals(i,g)), ...
                    'HorizontalAlignment',align,'FontSize',10,'Color',colors(g,:)*.85);
            end
        end
        legend(ax,h,{'逐毫秒执行的训练标签','17 ms 保持的训练标签'},'Location','southoutside', ...
            'Orientation','horizontal','FontName',font,'Box','off');
    end
    out=fullfile(d,'matched_clocks.png');
    if ~isfile(out), exportgraphics(fig,out,'Resolution',130,'BackgroundColor','white'); end
end
