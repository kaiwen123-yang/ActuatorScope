% Rebuild the paired estimates from published CSVs, no labels or weights.
verifyMismatch(fileparts(fileparts(mfilename('fullpath'))));
function verifyMismatch(root)
    d=fullfile(root,'results');
    for tag=["mm_score","mm_score_extra"]
        rd=@(suffix)readtable(fullfile(d,tag+suffix+".csv"), ...
            'TextType','string','VariableNamingRule','preserve');
        a=rd(""); p=rd("_parents"); c=rd("_comparisons"); r=rd("_runs");
        f=rd("_checks");
        assert(all(f.max_prefix_rad<1e-6));
        if tag=="mm_score"
            assert(height(a)==168 && height(f)==26);
            main=a;
        else
            assert(height(a)==196 && height(f)==32);
        end
        take=@(t,x,m)t(t.group==x.group & t.model==m & t.view==x.view,:);
        for i=1:height(a)
            x=a(i,:); u=take(p,x,x.model); v=take(r,x,x.model);
            assert(height(u)==48 && numel(unique(u.parent_id))==48 && height(v)==x.seeds);
            for m=["q_all","q0","effect","regret"]
                assert(abs(mean(u.(m))-x.(m))<1e-7);
                assert(abs(mean(v.(m))-x.(m))<1e-7);
                assert(abs(mean(v.(m+"_p95"))-x.(m+"_p95"))<1e-7);
                if tag=="mm_score_extra" && ~ismember(x.model,["basis","constant"])
                    b=take(main,x,x.model); assert(b.(m)==x.(m));
                end
                if x.group=="novel"
                    z=a(a.view==x.view & a.model==x.model & ismember(a.group,["combo","unseen"]),:);
                    assert(height(z)==2 && abs(mean(z.(m))-x.(m))<1e-7);
                end
            end
        end
        for i=1:height(c)
            x=c(i,:);
            l=take(p,x,x.model); b=take(p,x,x.reference);
            assert(isequal(l.parent_id,b.parent_id));
            diff=l.(x.metric)-b.(x.metric);
            assert(abs(mean(diff)-x.delta)<1e-7);
        end
        fprintf('%s verified %d summaries, %d parents, %d paired effects.\n',tag,height(a),height(p),height(c));
    end
    names=["na","kernel","gray2","wide2","gray6","wide6","gru","naid","noinfo","nores","noadapt","full"];
    labels={'官方力矩适配','因果核','灰箱 · 2 步','扩展灰箱 · 2 步','灰箱 · 6 步','扩展灰箱 · 6 步', ...
        'GRU + 同求解头','官方编码器 + 同求解头','去信息门控','去残差方向','去自适应调制','完整 Transformer'};
    fig=figure('Visible','off','Position',[30 30 1280 760]);
    guard=onCleanup(@()close(fig));
    theme(fig,'light'); font='Microsoft YaHei';
    l=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
    title(l,'训练未见的摩擦机理  |  同父九方案比较','FontName',font,'FontSize',18);
    subtitle(l,'48 个独立模拟父试验  ·  未见摩擦与复合失配等权  ·  横线为 95% 整父重采样区间，横轴采用对数刻度', ...
        'FontName',font,'FontSize',11);
    titles=["平均位置误差 (mrad)","选择损失 (mrad)"];
    columns=["q_all","regret"];
    colors=[.01 .40 .43;.8 .31 .05];
    a=main(main.group=="novel",:);
    for k=1:2
        key=columns(k);
        ax=nexttile(l); hold(ax,'on');
        lo=min(a.(key+"_lo"))*.76; hi=max(a.(key+"_hi"))*2.0;
        assert(lo>0);
        set(ax,'XScale','log','XLim',[lo hi],'YLim',[.5 12.5],'YDir','reverse',...
            'YTick',1:12,'YTickLabel',labels,'FontName',font,'FontSize',10,'Box','off',...
            'XGrid','on','GridAlpha',.11,'MinorGridAlpha',.06);
        title(ax,titles(k),'FontName',font,'FontSize',14);
        patch(ax,[lo hi hi lo],[11.55 11.55 12.45 12.45],[.93 .97 .96],'EdgeColor','none');
        for cut=[2.5 6.5 8.5], yline(ax,cut,':','Color',[.46 .55 .61]); end
        h=gobjects(1,2);
        for j=1:2
            v=["nominal","stress"];
            for i=1:numel(names)
                row=a(a.model==names(i) & a.view==v(j),:); y=i+(j-1.5)*.34;
                x=row.(key); L=row.(key+"_lo"); R=row.(key+"_hi");
                plot(ax,[L R],[y y],'-','Color',colors(j,:),'LineWidth',1.6);
                h(j)=scatter(ax,x,y,34,colors(j,:),'filled');
                text(ax,R*(hi/lo)^.018,y,sprintf('%.3g',x),'FontSize',9,'Color',colors(j,:)*.85);
            end
        end
        legend(ax,h,{'标称观测','通信与噪声压力'},'Location','southoutside', ...
            'Orientation','horizontal','Box','off','FontName',font);
    end
    path=fullfile(d,'mm_comparison.png');
    if ~isfile(path)
        exportgraphics(fig,path,'Resolution',126,'BackgroundColor','white');
    end
end
