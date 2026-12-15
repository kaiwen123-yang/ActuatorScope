% AS-007C. Development mechanisms only. Access only train; score no method.
checkPairs(fileparts(fileparts(mfilename('fullpath'))));

function checkPairs(root)
    d=ascope.design(root);
    idx=find(d.meta.split=="train");
    pre=d.meta(idx,:);
    command=d.command(1:1201,idx);
    p=ascope.parameters();
    truth=load(fullfile(root,'data','raw','ak60_v1','train','truth.mat'),'truth');
    % Fixed factors across interventions and exact replicas of each history.
    a=1:2:96; b=a+1;
    strong=abs(command(983,a)'-pre.q0(a))>.2;
    variants=["reference","AA","BB","no_integrator","conditional", ...
        "no_friction","rigid","zero_aw","low_ceiling","gap_4p8mrad", ...
        "cancel_aw","constant_R","delay_5ms","tau_069ms"];
    allResults=table();
    for variant=variants
        trial=p; r=command;
        switch variant
            case "AA"
                r(:,b)=r(:,a);
            case "BB"
                r(:,a)=r(:,b);
            case "no_integrator"
                trial.controller="none";
            case "conditional"
                trial.controller="conditional";
            case "no_friction"
                trial.friction="off";
            case "rigid"
                trial.elastic=false;
            case "zero_aw"
                trial.aw=0;
            case "low_ceiling"
                trial.vMax=4;
            case "gap_4p8mrad"
                trial.gap=deg2rad(.55)/2;
            case "cancel_aw"
                trial.aw=p.ki/p.kp;
            case "constant_R"
                trial.thermal=false;
            case "delay_5ms"
                trial.delay=5;
            case "tau_069ms"
                trial.L=p.R*0.00069;
        end
        y=ascope.rollout(trial,r,pre.ratio,pre.q0);
        if variant=="reference"
            assert(isequal(single(y.q),squeeze(truth.truth(1:1201,1,:))));
            assert(isequal(single(y.tau),squeeze(truth.truth(1:1201,3,:))));
            reference=y;
        end
        % Check exact state match under the model before sensor noise.
        before=991:1000;
        same=@(u)max(abs(u(before,a)-u(before,b)),[],1)'<1e-10;
        paired=same(y.a) & same(y.v) & same(y.i) & same(y.temp);
        q=rmsPairs(y.q,a,b); tau=rmsPairs(y.tau,a,b);
        integral=abs(y.integ(1001,a)-y.integ(1001,b))';
        if any(variant==["AA","BB"])
            assert(all(paired & q==0 & tau==0));
        end
        if any(variant==["conditional","no_integrator","cancel_aw"])
            assert(all(q(strong)<1e-10 & tau(strong)<1e-10));
        end
        if variant=="reference"
            assert(isequal(strong,paired) && all(q(strong)>1e-5));
        end
        for mask=[true false]
            ix=strong==mask;
            result=table(variant,mask,nnz(ix),nnz(paired(ix)), ...
                median(integral(ix)),median(q(ix)),median(tau(ix)), ...
                'VariableNames',{'variant','strong','pairs','state_matched', ...
                'median_abs_I_gap_Nm','median_q_rms_rad','median_tau_rms_Nm'});
            allResults=[allResults;result]; %#ok<AGROW>
        end
        if variant=="conditional"
            control=y;
        end
    end
    disp(allResults(allResults.strong,:))
    writetable(allResults,fullfile(root,'results','train_controls.csv'));
    % Export only when missing. The PNG writer embeds the current timestamp.
    if ~isfile(fullfile(root,'results','paired_reversal.png'))
        drawPair(root,command,reference,control,pre.trace_id(1))
    end
end

function value=rmsPairs(q,a,b)
    rows=1002:1201;
    value=sqrt(mean((q(rows,a)-q(rows,b)).^2,1))';
end

function drawPair(root,r,y,c,id)
    f=figure('Visible','off','Position',[100 100 1040 675]);
    guard=onCleanup(@()close(f));
    theme(f,'light');
    tiles=tiledlayout(f,2,2,'Padding','compact','TileSpacing','compact');
    title(tiles,'What remains after the same 10 ms command history?', ...
        'FontSize',16,'Color',[.09 .18 .28]);
    subtitle(tiles,"Synthetic drive   /   "+extractBefore(id,strlength(id)-1)+ ...
        "   /   Reversal at 0 ms",'Interpreter','none');
    t=-1000:200;
    data={r,y.integ,rad2deg(y.q),rad2deg(c.q)};
    names={'Position request (rad)','Hidden integral term (N m)', ...
        'Load angle with back-calculation (deg)','Load angle with conditional integration (deg)'};
    for k=1:4
        ax=nexttile(tiles);
        plot(ax,t,data{k}(:,1),'Color',[0 .4 .45],'LineWidth',2.4);
        hold(ax,'on');
        plot(ax,t,data{k}(:,2),'--','Color',[.82 .30 .1],'LineWidth',1.8);
        xline(ax,0,':','LineWidth',1.2);
        if k<3
            xlim(ax,[-25 20]); xline(ax,-10,':','LineWidth',1.2);
        else
            xlim(ax,[-20 200]);
        end
        title(ax,names{k},'FontSize',12);
        grid(ax,'on'); set(ax,'Box','off','GridAlpha',.11,'FontSize',10);
        xlabel(ax,'Time from reversal (ms)');
        if k==1
            legend(ax,{'A','B'},'Location','best','Orientation','horizontal','Box','off');
        end
    end
    exportgraphics(f,fullfile(root,'results','paired_reversal.png'), ...
        'Resolution',130,'BackgroundColor','white');
end
