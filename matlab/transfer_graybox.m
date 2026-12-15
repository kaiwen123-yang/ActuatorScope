% AS-008T. Frozen v1 physics on paired, randomly timed J validation signals.
% Run from the repository root: run('matlab/transfer_graybox.m')
transferAxis(fileparts(fileparts(mfilename('fullpath'))));

function transferAxis(root)
    started=tic;
    out=fullfile(root,'results');
    folder=fullfile(root,'data','raw','jitter_v2');
    frozen=readtable(fullfile(out,'graybox_v1_frozen.csv'),'TextType','string');
    assert(isequal(frozen.model,["backcalc";"integrate";"conditional"]));
    assert(all(frozen.selected==1 & frozen.n_traces==96));
    p=rmfield(ascope.parameters(),{'controller','aw','delay'});
    assert(p.revision=="ak60-sim-v1" && p.Ts==0.001 && p.sub==8);
    meta=validationRows(fullfile(out,'jitter_manifest.csv'));
    a=meta(1:192,:); b=meta(193:end,:);
    assert(all(a.source=="ideal" & b.source=="sampled"));
    assert(all(a.sub==8 & b.sub==16));
    keys={'pair_id','member','cut','ratio','local_column','duration', ...
        'common','strong','order_only','obs_seed','command_sha256'};
    assert(isequal(a(:,keys),b(:,keys)));
    assert(isequal(a.local_column,(1:192)') && all(a.member(1:2:end)=="A") ...
        && all(a.member(2:2:end)=="B") && numel(unique(a.pair_id))==96);
    same={'pair_id','cut','ratio','duration','common','strong','order_only'};
    assert(isequal(a(1:2:end,same),a(2:2:end,same)));
    assert(all(ismember(a.ratio,[0.5 1])) && all(a.duration+a.common<=38));

    % Two domains must use exactly the same reference, initial equilibrium
    % and load. Neither the physical source identifier nor cut enters F.
    [u,rx]=inputWindow(folder,a);
    [other,rx2]=inputWindow(folder,b);
    assert(isequal(u,other) && isequal(rx,rx2));
    pred=zeros(200,192,2,3);
    for k=1:height(frozen)
        pred(:,:,:,k)=frozenPrediction(p,frozen(k,:),u,a.ratio);
    end
    assert(all(isfinite(pred),'all'));
    % Both sources share this one prediction tensor, sealed before scoring.
    pair=[scoreSource(folder,a,pred,frozen.model); ...
          scoreSource(folder,b,pred,frozen.model)];
    summary=summarize(pair);
    assert(height(pair)==2304 && height(summary)==360);
    writetable(pair,fullfile(out,'graybox_transfer_pairs.csv'));
    writetable(summary,fullfile(out,'graybox_transfer_summary.csv'));
    disp(summary(summary.horizon_ms==200 & summary.stratum=="all",:));
    fprintf('J val: 96 paired commands x 2 sources. Elapsed %.2f s.\n',toc(started));
end

function m=validationRows(path)
    % Fixed J2 export: header, 192 train + 192 val rows per source.
    % Select only the two validation blocks and the fields needed for QA.
    opt=delimitedTextImportOptions('NumVariables',20);
    opt.Delimiter=',';
    opt.VariableNamesLine=1;
    opt.VariableNames={'trace_id','pair_id','split','member','seed','q0', ...
        'ratio','cut','duration','common','reversal_sign','strong', ...
        'order_only','obs_seed','source','sub','local_column', ...
        'command_sha256','signals_sha256','truth_sha256'};
    opt.DataLines=[194 385;578 769];
    opt=setvartype(opt,1:20,'string');
    opt=setvartype(opt,[7:10 12:14 16:17],'double');
    opt.SelectedVariableNames=opt.VariableNames([2:4 7:10 12:20]);
    m=readtable(path,opt);
    assert(height(m)==384 && all(m.split=="val"));
end

function [u,rx]=inputWindow(folder,m)
    raw=load(fullfile(folder,m.source(1),'val','signals.mat'),'signals','obsFields','t');
    assert(isequal(raw.obsFields,["command","angle","speed","age","repeat","i","temp","stamp"]));
    assert(isequal(size(raw.signals),[2001 8 192]));
    assert(max(abs(raw.t(:)-(0:2000)'/1000))<1e-10);
    assert(isequal(ascope.wavehash(raw.signals(:,1,:)),m.command_sha256));
    assert(isequal(ascope.wavehash(raw.signals),m.signals_sha256));
    u=zeros(251,192);
    rx=zeros(50,3,192,'single');
    for j=1:192
        c=m.cut(j);
        x=raw.signals(:,:,j);
        [h,f]=ascope.window(x,c,50,200);
        rx(:,:,j)=x(c-50:c-1,[4 5 8]); % Only for the matched-clock assertion.
        x(1:c-51,:)=NaN;
        x(c+200:end,:)=NaN;
        x(:,2:end)=NaN; % Even historical telemetry is unavailable to F.
        [clean,plan]=ascope.window(x,c,50,200);
        assert(isequal(clean(:,1),h(:,1)) && isequal(plan,f));
        u(:,j)=double([clean(:,1);plan;plan(end)]);
    end
    assert(all(u(1:12,:)==u(1,:),'all') && all(u(51,:)==u(1,:)));
    assert(isequal(u(51:250,1:2:end),u(51:250,2:2:end)));
end

function out=frozenPrediction(p,fit,u,ratio)
    p.controller=fit.model;
    p.aw=fit.beta_per_s;
    p.delay=fit.delay_ticks;
    y=ascope.rollout(p,u,ratio,u(1,:));
    out=cat(3,y.q(52:251,:),y.tau(52:251,:));
end

function tab=scoreSource(folder,m,pred,models)
    raw=load(fullfile(folder,m.source(1),'val','truth.mat'),'truth','targetFields','t');
    assert(isequal(raw.targetFields([1 3]),["q" "tau"]));
    assert(isequal(ascope.wavehash(raw.truth),m.truth_sha256));
    ref=zeros(200,192,2);
    for j=1:192
        rows=m.cut(j)+(1:200);
        assert(max(abs(raw.t(rows)-raw.t(m.cut(j))-(1:200)'/1000))<1e-10);
        ref(:,j,:)=reshape(double(raw.truth(rows,[1 3],j)),200,1,2);
    end
    tab=table();
    for k=1:numel(models)
        err=pred(:,:,:,k)-ref;
        for h=[20 50 100 200]
            g=m(1:2:end,{'source','pair_id','cut','ratio','strong','order_only','duration','common'});
            g.model=repmat(models(k),96,1);
            g.horizon_ms=repmat(h,96,1);
            q=columnRMS(err(1:h,:,1));
            t=columnRMS(err(1:h,:,2));
            g.q_a_rad=q(1:2:end); g.q_b_rad=q(2:2:end);
            g.tau_a_Nm=t(1:2:end); g.tau_b_Nm=t(2:2:end);
            g.q_pair_rad=(g.q_a_rad+g.q_b_rad)/2;
            g.tau_pair_Nm=(g.tau_a_Nm+g.tau_b_Nm)/2;
            g.q_contrast_error_rad=columnRMS(err(1:h,1:2:end,1)-err(1:h,2:2:end,1));
            g.q_contrast_ref_rad=columnRMS(ref(1:h,1:2:end,1)-ref(1:h,2:2:end,1));
            tab=[tab;g]; %#ok<AGROW>
        end
    end
end

function y=columnRMS(x)
    y=sqrt(mean(x.^2,1))';
end

function s=summarize(t)
    % Within each subset every A/B pair has equal weight.
    strength=["weak";"strong"];
    pulse=["order_plus_mean";"order_only"];
    level=["load_half";"load_one"];
    strength=strength(t.strong+1);
    pulse=pulse(t.order_only+1);
    level=level(2*t.ratio);
    groups=[repmat("all",height(t),1) strength pulse level ...
        strength+"_"+pulse+"_"+level];
    s=table();
    for j=1:size(groups,2)
        [id,source,model,horizon_ms,stratum]=findgroups( ...
            t.source,t.model,t.horizon_ms,groups(:,j));
        g=table(source,model,horizon_ms,stratum);
        g.n_pairs=splitapply(@numel,t.q_pair_rad,id);
        g.q_rmse_rad=splitapply(@mean,t.q_pair_rad,id);
        g.q_worst_pair_rad=splitapply(@max,t.q_pair_rad,id);
        g.tau_rmse_Nm=splitapply(@mean,t.tau_pair_Nm,id);
        g.tau_worst_pair_Nm=splitapply(@max,t.tau_pair_Nm,id);
        g.q_contrast_error_rad=splitapply(@mean,t.q_contrast_error_rad,id);
        g.q_contrast_ref_rad=splitapply(@mean,t.q_contrast_ref_rad,id);
        counts=[96 48 48 48 12];
        assert(all(g.n_pairs==counts(j)));
        s=[s;g]; %#ok<AGROW>
    end
end
