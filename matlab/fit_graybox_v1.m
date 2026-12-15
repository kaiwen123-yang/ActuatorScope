% AS-008G. Synthetic known-structure diagnostic, not a hardware model.
% Run from the repository root: run('matlab/fit_graybox_v1.m')
identifyAxis(fileparts(fileparts(mfilename('fullpath'))));

function identifyAxis(root)
    clockStart=tic;
    folder=fullfile(root,'data','raw','ak60_v1');
    out=fullfile(root,'results');
    % Neither value nor an initial estimate of the hidden fields is retained.
    base=rmfield(ascope.parameters(),{'aw','delay','controller'});
    assert(base.revision=="ak60-sim-v1" && base.Ts==0.001);
    train=readInputs(fullfile(folder,'train'),96);
    [u,q0]=commands(train.signals);
    [ratio,~]=knownLoad(6);
    obs=alignedTrainingAngles(train.signals);
    models=["backcalc";"integrate";"conditional"];
    scores=zeros(0,6);
    % Profile discrete delays at every coefficient. No grid from generator.
    for beta=0:8:40
        profile(beta,1);
    end
    [~,best]=min(scores(:,4));
    centre=scores(best,2);
    fminbnd(@(b)profile(b,1),max(0,centre-8),min(40,centre+8), ...
        optimset('TolX',1e-3,'MaxFunEvals',22,'Display','off'));
    for m=2:3
        profile(0,m); % Independent delay search for each simplified model.
    end
    ix=zeros(3,1);
    for m=1:3
        rows=find(scores(:,1)==m);
        [~,k]=min(scores(rows,4));
        ix(m)=rows(k);
    end
    search=table(models(scores(:,1)),scores(:,2),scores(:,3),scores(:,4), ...
        scores(:,5),scores(:,6),ismember((1:size(scores,1))',ix), ...
        'VariableNames',{'model','beta_per_s','delay_ticks','train_angle_rmse_rad', ...
        'n_traces','n_fresh','selected'});
    frozen=search(ix,:);
    writetable(search,fullfile(out,'graybox_v1_search.csv'));
    writetable(frozen,fullfile(out,'graybox_v1_frozen.csv'));
    disp(frozen);

    % Recompute with the native delay buffer to check the shift optimization.
    for m=1:3
        p=configure(base,models(m),frozen.beta_per_s(m),frozen.delay_ticks(m));
        y=ascope.rollout(p,u,ratio,q0);
        assert(abs(cost(y.a,obs,0)-frozen.train_angle_rmse_rad(m))<1e-12);
    end
    val=readInputs(fullfile(folder,'val'),32);
    [cmd,init]=commands(val.signals);
    % Negative control: replace ALL future telemetry before input extraction.
    val.signals(1001:end,2:end,:)=NaN;
    [poisoned,initial]=commands(val.signals);
    assert(isequal(cmd,poisoned) && isequal(init,initial));
    [r,sids]=knownLoad(2);
    pred=zeros(200,32,2,3);
    for m=1:3
        p=configure(base,models(m),frozen.beta_per_s(m),frozen.delay_ticks(m));
        y=ascope.rollout(p,cmd,r,init);
        pred(:,:,:,m)=cat(3,y.q(52:251,:),y.tau(52:251,:));
        z=ascope.rollout(p,poisoned,r,initial);
        assert(isequal(pred(:,:,:,m),cat(3,z.q(52:251,:),z.tau(52:251,:))));
    end
    assert(all(isfinite(pred),'all'));
    % Only now open simulated labels, owned exclusively by the scorer.
    [pair,summary]=scoreOnly(folder,pred,sids,models);
    writetable(pair,fullfile(out,'graybox_v1_pairs.csv'));
    writetable(summary,fullfile(out,'graybox_v1_summary.csv'));
    disp(summary);
    fprintf('train=96, val=32, fit candidates=%d, elapsed %.2f s\n', ...
        height(search),toc(clockStart));

    function objective=profile(beta,idx)
        % Equilibrium reset and constant initial reference imply a pure
        % time shift for an integer delay on the incoming command only.
        cfg=configure(base,models(idx),beta,0);
        sim=ascope.rollout(cfg,u,ratio,q0);
        block=zeros(4,6);
        for d=0:3
            loss=cost(sim.a,obs,d);
            block(d+1,:)=[idx beta d loss size(u,2) numel(obs.value)];
        end
        scores=[scores;block];
        objective=min(block(:,4));
    end
end

function p=configure(base,model,beta,d)
    p=base;
    p.controller=model;
    p.aw=beta;
    p.delay=d;
end

function data=readInputs(folder,n)
    data=load(fullfile(folder,'signals.mat'),'signals','input_fields','t');
    assert(isequal(size(data.signals),[6001 8 n]));
    assert(isequal(data.input_fields,["command","angle","speed","age", ...
        "repeat","i","temp","stamp"]));
    assert(max(abs(data.t(:)-(0:6000)'/1000))<1e-11);
end

function [u,q0]=commands(signals)
    % A known equilibrium 50 ms before reversal. Only references are used.
    [h,f]=ascope.window(signals,1001,50,200,false);
    u=double(squeeze([h(:,1,:);f]));
    q0=u(1,:);
    assert(all(u(1:32,:)==q0,'all'));
    assert(isequal(u(51:end,1:2:end),u(51:end,2:2:end)));
    % rollout emits the pre-update state. Final dummy input is never applied.
    u=[u;u(end,:)];
end

function [ratio,sids]=knownLoad(nPairs)
    % Fixed order of the eight v1 development settings (plan_phase1).
    % Known inertia is a privileged physical input. No full manifest read.
    ratio=repelem([0.5 1],8*nPairs);
    sids=repelem([1;2;4;5;10;11;13;14],nPairs);
end

function o=alignedTrainingAngles(signals)
    rows=983:1201;
    a=double(squeeze(signals(rows,2,:)));
    source=round(1000*double(squeeze(signals(rows,8,:))));
    fresh=squeeze(signals(rows,5,:))==0;
    assert(all(source<=rows'-1,'all'));
    assert(all(diff(source)>=0,'all'));
    mask=fresh & source>=982;
    assert(all(sum(mask,1)>0));
    [~,tr]=find(mask);
    % Local row 1 is t=950 ms. Fresh source stamps index simulated a.
    o.index=source(mask)-950+1+251*(tr-1);
    o.value=a(mask);
    o.weight=1./(size(a,2)*sum(mask,1)');
    o.weight=o.weight(tr);
    assert(abs(sum(o.weight)-1)<1e-10);
end

function rmse=cost(a,o,d)
    e=a(o.index-d)-o.value;
    rmse=sqrt(sum(o.weight.*e.^2));
end

function [pair,summary]=scoreOnly(folder,pred,sids,models)
    label=load(fullfile(folder,'val','truth.mat'),'truth','target_fields','t');
    assert(isequal(label.target_fields([1 3]),["q" "tau"]));
    assert(max(abs(label.t(1002:1201)-((1001:1200)'/1000)))<1e-11);
    ref=double(permute(label.truth(1002:1201,[1 3],:),[1 3 2]));
    pair=table();
    summary=table();
    for m=1:3
        err=pred(:,:,:,m)-ref;
        for h=[20 50 100 200]
            q=sqrt(mean(err(1:h,:,1).^2,1))';
            t=sqrt(mean(err(1:h,:,2).^2,1))';
            a=(1:2:31)'; b=a+1;
            qa=q(a); qb=q(b); ta=t(a); tb=t(b);
            qm=(qa+qb)/2; tm=(ta+tb)/2;
            pair=[pair; table(repmat(models(m),16,1),repmat(h,16,1), ...
                compose("S%03d_val_%02d",sids,repmat([1;2],8,1)), ...
                a,b,qa,qb,qm,ta,tb,tm,'VariableNames', ...
                {'model','horizon_ms','pair_id','col_a','col_b','q_a_rad', ...
                'q_b_rad','q_pair_rad','tau_a_Nm','tau_b_Nm','tau_pair_Nm'})]; %#ok<AGROW>
            % Each condition has exactly two pairs. Paired means have equal weight.
            summary=[summary;table(models(m),h,numel(qm),mean(qm),max(qm), ...
                mean(tm),max(tm),'VariableNames',{'model','horizon_ms', ...
                'n_pairs','q_rmse_rad','q_worst_pair_rad','tau_rmse_Nm', ...
                'tau_worst_pair_Nm'})]; %#ok<AGROW>
        end
    end
    assert(height(pair)==192 && height(summary)==12);
end
