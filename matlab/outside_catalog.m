% AS-008O. Synthetic J validation scenarios outside the four known models.
% Run from the repository root: run('matlab/outside_catalog.m')
outsideAxis(fileparts(fileparts(mfilename('fullpath'))));

function outsideAxis(root)
    clockStart=tic;
    out=fullfile(root,'results');
    frozen=readtable(fullfile(out,'graybox_v1_frozen.csv'),'TextType','string');
    fit=frozen(frozen.model=="backcalc",:);
    assert(height(fit)==1 && fit.selected==1);
    [u,meta]=validationCommands(root);
    % Lock all forecasts from single-precision command logs alone. No
    % history labels or scenario parameters reach the candidate dynamics.
    [history,pred]=catalogue(double(single(u)),fit);
    digest=forecastDigest(pred);
    names=["ideal_grid";"sampled_grid";"ideal_mid";"sampled_mid"; ...
        "slow_grid";"fast_grid";"slow_mid";"fast_mid"];
    cases=table(names,[0;200;0;200;140;280;140;280], ...
        logical([0;0;1;1;0;0;1;1]),'VariableNames',{'scenario','hz','middle'});
    choices=table();
    for k=1:height(cases)
        [angle,age]=historyTelemetry(cases(k,:),u(1:50,:),meta);
        [timed,pooled,loss,bias,count]=choose(history,angle,age);
        src=repmat(names(k),height(meta),1);
        tab=table(src,meta.trace_id,count,timed,pooled,'VariableNames', ...
            {'scenario','trace_id','fresh','timed','pooled'});
        for j=1:4
            tab.("rmse_"+j)=loss(:,j);
            tab.("abs_bias_"+j)=bias(:,j);
        end
        tab.forecast_sha256=repmat(digest,height(tab),1);
        choices=[choices;tab]; %#ok<AGROW>
    end
    % No post-cut target states have been generated at this point.
    writetable(choices,fullfile(out,'outside_catalog_choices.csv'));
    assert(digest==forecastDigest(pred));
    traces=table(); summary=table();
    for k=1:height(cases)
        s=choices(choices.scenario==names(k),:);
        assert(isequal(s.trace_id,meta.trace_id));
        [z,g]=score(cases(k,:),s,u,meta,pred);
        traces=[traces;z]; %#ok<AGROW>
        summary=[summary;g]; %#ok<AGROW>
    end
    assert(height(traces)==1536 && height(summary)==24);
    writetable(traces,fullfile(out,'outside_catalog_traces.csv'));
    writetable(summary,fullfile(out,'outside_catalog_summary.csv'));
    disp(summary(summary.strength=="all",:));
    fprintf('AS-008O: 96 J pairs x 8 virtual objects, %.2f s.\n',toc(clockStart));
end

function [u,m]=validationCommands(root)
    % Reconstruct the exact double references used by J. Verify their
    % logged precision against only the existing development validation set.
    d=ascope.jitter_design();
    keep=d.meta.split=="val";
    m=d.meta(keep,:); cmd=d.command(:,keep);
    assert(height(m)==192 && numel(unique(m.pair_id))==96);
    assert(all(m.pair_id(1:2:end)==m.pair_id(2:2:end)));
    assert(all(m.duration+m.common<=38));
    raw=load(fullfile(root,'data','raw','jitter_v2','ideal','val','signals.mat'),'signals');
    assert(isequal(single(cmd),squeeze(raw.signals(:,1,:))));
    u=zeros(251,192);
    for j=1:192
        u(:,j)=cmd(m.cut(j)+(-50:200),j);
    end
    assert(all(u(1:12,:)==u(1,:),'all') && all(u(1,:)==m.q0'));
    assert(isequal(u(51:end,1:2:end),u(51:end,2:2:end)));
    % The last row emits the final state without applying another command.
    u(end,:)=u(end-1,:);
end

function [past,pred]=catalogue(cmd,fit)
    p=rmfield(ascope.parameters(),{'controller','delay','aw','sub'});
    assert(p.revision=="ak60-sim-v1" && p.Ts==0.001);
    p.aw=fit.beta_per_s; p.delay=fit.delay_ticks; p.controller=fit.model;
    ratio=[0.5 1 0.5 1];
    past=zeros(50,192,4); pred=zeros(200,192,4);
    for j=1:4
        r=repmat(ratio(j),192,1);
        if j<=2
            p.sub=8;
            y=ascope.rollout(p,cmd,r,cmd(1,:));
        else
            p.sub=16;
            y=ascope.current_loop(p,cmd,r,cmd(1,:));
        end
        past(:,:,j)=y.a(1:50,:);
        pred(:,:,j)=y.q(52:251,:);
    end
    assert(all(isfinite(pred),'all') && all(isfinite(past),'all'));
end

function hash=forecastDigest(pred)
    digest=java.security.MessageDigest.getInstance('SHA-256');
    [~,~,endian]=computer;
    if endian=='B'
        pred=swapbytes(pred);
    end
    digest.update(typecast(pred(:),'int8'));
    hash=lower(string(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[])));
end

function y=target(cfg,u,m)
    p=ascope.parameters();
    r=m.ratio;
    if cfg.middle
        r(:)=0.75;
    end
    if cfg.hz==0
        p.sub=8;
        y=ascope.rollout(p,u,r,u(1,:));
    else
        p.sub=16;
        p.inner=struct('hz',cfg.hz);
        y=ascope.current_loop(p,u,r,u(1,:));
    end
end

function [angle,age]=historyTelemetry(cfg,u,m)
    % First reconstruct ONLY the pre-cut plant. Prior constant equilibrium
    % rows restore the observation generator's time origin and random draws.
    assert(size(u,1)==50);
    y=target(cfg,u,m);
    if cfg.hz==0
        current=y.i;
    else
        current=y.iSense;
    end
    angle=zeros(50,192); age=zeros(50,192);
    for j=1:192
        n=m.cut(j)-1;
        prefix=repmat([m.q0(j) 0 0 25],n-50,1);
        data=[prefix; y.a(:,j) y.v(:,j) current(:,j) y.temp(:,j)];
        obs=ascope.observe((0:n-1)'*0.001,data,4000000+m.seed(j),"nominal");
        angle(:,j)=double(single(obs.q(end-49:end)));
        age(:,j)=double(single(obs.age(end-49:end)));
    end
end

function [timed,pooled,loss,bias,count]=choose(history,angle,age)
    source=(1:50)'-round(age*1000);
    assert(all(diff(source)>=0,'all') && all(age>=0,'all'));
    valid=source>=1 & [true(1,192);diff(source)>0];
    count=sum(valid,1)';
    assert(all(count>0));
    row=max(source,1)+50*(0:191);
    loss=zeros(192,4); bias=loss;
    for k=1:4
        a=history(:,:,k);
        e=a(row)-angle;
        e(~valid)=0;
        loss(:,k)=sqrt(sum(e.^2,1)'./count);
        bias(:,k)=abs(sum(e,1)')./count;
    end
    [~,timed]=min(loss,[],2);
    [~,pooled]=min(bias,[],2);
end

function [z,g]=score(cfg,s,u,m,pred)
    y=target(cfg,u,m);
    ref=double(single(y.q(52:251,:)));
    e=squeeze(sqrt(mean((pred-ref).^2,1)));
    assert(isequal(size(e),[192 4]) && all(isfinite(e),'all'));
    [best,which]=min(e,[],2);
    timed=e(sub2ind(size(e),(1:192)',s.timed));
    pooled=e(sub2ind(size(e),(1:192)',s.pooled));
    z=table(s.scenario,m.pair_id,m.member,m.strong,m.order_only,m.ratio, ...
        s.timed,s.pooled,which,timed,pooled,best,timed-best,pooled-best, ...
        'VariableNames',{'scenario','pair_id','member','strong','order_only', ...
        'grid_ratio','timed','pooled','best_id','timed_rad','pooled_rad', ...
        'best_rad','timed_gap_rad','pooled_gap_rad'});
    z.target_ratio=z.grid_ratio;
    if cfg.middle
        z.target_ratio(:)=0.75;
    end
    for j=1:4
        z.("candidate_"+j+"_rad")=e(:,j);
    end
    assert(all(z.timed_gap_rad>=0 & z.pooled_gap_rad>=0));
    g=table();
    for str=["all","strong","weak"]
        keep=str=="all" | m.strong==(str=="strong");
        r=z(keep,:);
        pairMean=@(x) mean(reshape(x,2,[]),1);
        assert(all(r.pair_id(1:2:end)==r.pair_id(2:2:end)));
        assert(height(r)==96+96*(str=="all"));
        row=table(cfg.scenario,str,height(r)/2,sum(r.timed==r.best_id), ...
            sum(r.pooled==r.best_id),mean(pairMean(r.timed_rad)), ...
            mean(pairMean(r.pooled_rad)),mean(pairMean(r.best_rad)), ...
            mean(pairMean(r.timed_gap_rad)),mean(pairMean(r.pooled_gap_rad)), ...
            max(pairMean(r.timed_rad)), ...
            'VariableNames',{'scenario','strength','n_pairs','timed_best_count', ...
            'pooled_best_count','timed_rad','pooled_rad','best_rad', ...
            'timed_gap_rad','pooled_gap_rad','timed_worst_pair_rad'});
        assert(abs(row.timed_rad-row.best_rad-row.timed_gap_rad)<1e-14);
        assert(abs(row.pooled_rad-row.best_rad-row.pooled_gap_rad)<1e-14);
        g=[g;row]; %#ok<AGROW>
    end
end
