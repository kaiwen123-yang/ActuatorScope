% Descriptive, paired development checks. No sealed responses are accessed.
summarizePanel(fileparts(fileparts(mfilename('fullpath'))));
function summarizePanel(root)
    folder=fullfile(root,'results');
    x=readtable(fullfile(folder,'forecast_pairs.csv'),'TextType','string');
    assert(height(x)==13312);
    out=table();
    archs=["Linear","Features","Kernel","MLP","GRU","TCN","Attn"];
    stream=RandStream('mt19937ar','Seed',120851);
    for source=["ideal","sampled"]
        for domain=["v1","ideal","sampled"]
            z=x(x.training_source==source & x.domain==domain,:);
            pairs=unique(z.pair_id);
            count=numel(pairs);
            % One bootstrap unit is a history pair, with seed means inside.
            draws=randi(stream,count,[count,5000]);
            for name=archs
                a=perPair(z,name,50,pairs);
                b=perPair(z,name,10,pairs);
                out=[out;diffRow(source,domain,name,50,name,10,a,b,draws)]; %#ok<AGROW>
            end
            for comp=["Kernel","TCN","Features"]
                a=perPair(z,"Attn",50,pairs);
                b=perPair(z,comp,50,pairs);
                out=[out;diffRow(source,domain,"Attn",50,comp,50,a,b,draws)]; %#ok<AGROW>
            end
        end
    end
    writetable(out,fullfile(folder,'forecast_contrasts.csv'));
    disp(out(out.training_source=="sampled" & out.domain=="sampled",:));
    f=fullfile(folder,'forecast_summary.png');
    if ~isfile(f)
        summary=readtable(fullfile(folder,'forecast_models.csv'),'TextType','string');
        tab=summary(summary.training_source=="sampled" & summary.domain=="sampled",:);
        names=["Kernel","Features","Linear","TCN","Attn","MLP","GRU"];
        vals=zeros(7,3);
        for j=1:7
            v=tab(tab.model==names(j),:);
            vals(j,:)=1000*[v.rmse200(v.history==10) v.rmse200(v.history==50) v.p95(v.history==50)];
        end
        fig=figure('Visible','off','Position',[50 50 1150 560]);
        guard=onCleanup(@()close(fig));
        theme(fig,'light');
        layout=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
        title(layout,'200 ms 负载角预测  |  平均误差与较差工况', ...
            'FontSize',17,'FontName','Microsoft YaHei','Color',[.08 .17 .26]);
        subtitle(layout,'训练用 v1 + J 采样电流环，验证用 J 采样电流环  ·  96 对仿真指令  ·  单位 mrad', ...
            'FontSize',12,'FontName','Microsoft YaHei');
        labels={'核回归','特征岭回归','线性岭回归','时序卷积','自注意力','多层感知机','GRU'};
        ax=nexttile(layout);
        h=barh(ax,vals(:,1:2),'EdgeColor','none','BarWidth',.86);
        h(1).FaceColor=[.64 .72 .79];h(2).FaceColor=[.02 .43 .45];
        styleAx(ax,labels,'配对平均 RMSE',18);
        for j=1:2
            for k=1:7
                text(ax,h(j).YEndPoints(k)+.20,h(j).XEndPoints(k),sprintf('%.2f',vals(k,j)), ...
                    'FontSize',10,'Color',[.08 .17 .26]);
            end
        end
        legend(ax,{'10 ms 历史','50 ms 历史'},'Location','southoutside','Orientation','horizontal', ...
            'FontName','Microsoft YaHei','Box','off');
        ax=nexttile(layout);
        barh(ax,vals(:,3),.54,'FaceColor',[.76 .32 .09],'EdgeColor','none');
        styleAx(ax,labels,'50 ms 历史下的第 95 百分位 RMSE',48);
        for k=1:7
            text(ax,vals(k,3)+.6,k,sprintf('%.2f',vals(k,3)),'FontSize',11,'Color',[.08 .17 .26]);
        end
        xlabel(ax,'数值越低越好。各训练种子分别计算后取平均。','FontName','Microsoft YaHei');
        exportgraphics(fig,f,'Resolution',130,'BackgroundColor','white');
    end
end

function styleAx(ax,labels,caption,limit)
    set(ax,'YTick',1:7,'YTickLabel',labels,'FontName','Microsoft YaHei','FontSize',11, ...
        'YDir','reverse','Box','off','XGrid','on','GridAlpha',.12,'XLim',[0 limit]);
    title(ax,caption,'FontSize',13,'FontName','Microsoft YaHei');
end

function r=diffRow(train,domain,first,hA,second,hB,a,b,draws)
    delta=a-b;
    d=sort(mean(delta(draws),1));
    r=table(train,domain,first,hA,second,hB,numel(a),sum(delta<0),sum(delta==0), ...
        mean(delta),median(delta),d(125),d(4875), ...
        'VariableNames',{'training_source','domain','first','history_a','second','history_b', ...
        'pairs','wins','ties','mean_first_minus_second','median_difference','p025','p975'});
end

function a=perPair(t,name,h,expected)
    m=t(t.model==name & t.history==h,:);
    [idx,key]=findgroups(m.pair_id);
    assert(isequal(key,expected));
    a=splitapply(@mean,m.rmse200,idx);
end
