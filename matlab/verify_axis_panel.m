% AS-009A. Recheck published aggregates without access to raw data or weights.
checkPanel(fileparts(fileparts(mfilename('fullpath'))));
function checkPanel(root)
    base=fullfile(root,'results');
    methods=["hold","drive","residual","state","paired","kernel"];
    profiles=["nominal","stress"];
    fields=["q","effect","regret"];
    panel=zeros(6,2,2);
    for groupIndex=1:2
        names=["axis","shifted"];
        key=names(groupIndex);
        read=@(suffix)readtable(fullfile(base,key+"_"+suffix+".csv"), ...
            'TextType','string','VariableNamingRule','preserve');
        s=read("summary"); p=read("parents"); r=read("runs");
        c=read("comparisons"); e=read("effects");
        assert(isequal([height(s),height(p),height(r),height(c),height(e)],[24 2304 64 84 512]));
        assert(all(e.max_prefix_mrad<.001) && all(r.traces==384 & r.parents==96));
        assert(all(r.plans==1+4*groupIndex) && all(r.worse_than_original>=0 & r.worse_than_original<=384));
        pick=@(t,m,h,v)t(t.model==m & t.stride_ms==h & t.view==v,:);
        for ix=1:height(s)
            a=s(ix,:);
            pp=pick(p,a.model,a.stride_ms,a.view);
            rr=pick(r,a.model,a.stride_ms,a.view);
            assert(height(pp)==96 && numel(unique(pp.parent))==96 && height(rr)==a.runs);
            for f=fields
                assert(abs(mean(rr.(f))-a.(f))<1e-9 && abs(mean(pp.(f))-a.(f))<1e-9);
                assert(abs(mean(rr.(f+"_p95"))-a.(f+"_p95"))<1e-9);
            end
            if a.stride_ms==10
                panel(methods==a.model,profiles==a.view,groupIndex)=a.effect;
            end
        end
        for ix=1:height(c)
            a=c(ix,:); f=a.metric;
            x=pick(p,a.model,a.stride_ms,a.view);
            y=pick(p,a.reference,a.stride_ms,a.view);
            assert(isequal(x.parent,y.parent));
            delta=x.(f)-y.(f);
            assert(abs(mean(delta)-a.delta)<1e-9 && nnz(delta<0)==a.parents_better);
        end
        fprintf('%s PASS: 24 groups, 2304 parent rows, 84 paired differences.\n',key);
    end
    fig=figure('Visible','off','Position',[30 30 1170 530]);
    guard=onCleanup(@()close(fig));
    theme(fig,'light');
    tl=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
    font='Microsoft YaHei';
    title(tl,'改变换向指令后，模型能否预测运动的变化？','FontName',font,'FontSize',18);
    subtitle(tl,'生效后的负载角差分 RMSE（mrad，越小越好）   |   9 帧历史，间隔 10 ms   |   96 个仿真开发父试验', ...
        'FontName',font,'FontSize',11);
    labels={'保持电流','动态电流','物理残差','联合估计','联合估计 + 差分损失','因果核对照'};
    titles=["四种训练脉冲 · 验证历史","八种变形脉冲 · 同批历史"];
    colors=[.015 .42 .44;.78 .32 .05];
    scale=max(panel,[],'all');
    for k=1:2
        ax=nexttile(tl);
        bars=barh(ax,panel(:,:,k),'BarWidth',.9,'EdgeColor','none');
        set(ax,'YDir','reverse','YTick',1:6,'YTickLabel',labels,'FontName',font,'FontSize',10, ...
            'XGrid','on','GridAlpha',.10,'Box','off','YLim',[.4,6.6],'XLim',[0 1.23*scale]);
        title(ax,titles(k),'FontName',font,'FontSize',13);
        yline(ax,5.5,':','Color',[.4 .5 .62]);
        for g=1:2
            bars(g).FaceColor=colors(g,:);
            for i=1:6
                text(ax,bars(g).YEndPoints(i)+.012*scale,bars(g).XEndPoints(i), ...
                    sprintf('%.2f',panel(i,g,k)),'FontSize',10,'Color',[.08 .14 .24]);
            end
        end
        legend(ax,bars,{'标称观测','延迟、丢包与噪声'},'Location','southoutside', ...
            'Orientation','horizontal','FontName',font,'Box','off');
    end
    out=fullfile(base,'axis_effects.png');
    if ~isfile(out)
        exportgraphics(fig,out,'Resolution',130,'BackgroundColor','white');
    end
end
