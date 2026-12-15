% AS-009J. Frozen unknown-parameter estimates and estimated motion starts.
% Development only. Run from repository root: run('matlab/joint_warm_start.m')
jointWarmStart(fileparts(fileparts(mfilename('fullpath'))));

function jointWarmStart(root)
    started=tic;
    folder=fullfile(root,'data','raw','continuous_v3','val');
    data=load(fullfile(folder,'signals.mat'),'past','stress','plan');
    visible=double(cat(4,data.past(:,[1 2 4],:),data.stress(:,[1 2 4],:)));
    assert(isequal(size(visible),[200 3 384 2]) && all(isfinite(visible),'all'));
    assert(isequal(visible(:,1,:,1),visible(:,1,:,2)));
    plan=double(data.plan);
    assert(isequal(size(plan),[200 384]) && all(isfinite(plan),'all'));
    fit=readtable(fullfile(root,'results','graybox_v1_frozen.csv'),'TextType','string');
    fit=fit(fit.model=="backcalc" & fit.selected==1,:);
    assert(height(fit)==1);
    p=ascope.parameters();
    p.controller=fit.model; p.aw=fit.beta_per_s; p.delay=fit.delay_ticks; p.sub=16;
    frozen=readEstimates(fullfile(root,'results','continuous_id_refined_traces.csv'));
    clocks=[50 200]; modes=["nominal" "stress"]; channels=["angle" "angle_current"];
    runs=cell(2,2,2);
    for mode=1:2
        for ch=1:2
            f=frozen(frozen.mode==modes(mode) & frozen.channels==channels(ch),:);
            assert(height(f)==384);
            % Estimates stay fixed across histories. Identifiers never enter
            % fitting, initialization, gating or propagation.
            rho=f.ratio_hat';
            hz=f.hz_hat';
            for h=1:2
                past=visible(end-clocks(h)+1:end,:,:,mode);
                [q,v,count,gate]=startingFit(past,p.Ts);
                request=reshape(past(:,1,:),clocks(h),[]);
                cmd=[request;plan;plan(end,:)];
                value=propagate(p,cmd,rho,hz,q,v,gate);
                assert(isequal(value(:,~gate,:,1),value(:,~gate,:,2),value(:,~gate,:,3)));
                if h==1
                    % Restore the AS-009C zero-reset baseline independently.
                    p.inner.hz=hz;
                    base=ascope.current_loop(p,cmd,rho,cmd(1,:));
                    reference=cat(3,base.q(52:end,:),base.tau(52:end,:));
                    delta=max(abs(reference-value(:,:,:,1)),[],'all');
                    assert(delta<1e-10);
                    fprintf('%s %s baseline difference %.5g\n',modes(mode),channels(ch),delta);
                end
                runs{h,mode,ch}=struct('value',value,'count',count,'gate',gate, ...
                    'identifier',f.trace_id);
            end
        end
    end
    scoreWarm(root,folder,runs,clocks,modes,channels);
    fprintf('AS-009J CPU elapsed %.2f s.\n',toc(started));
end

function f=readEstimates(path)
    % Select only these six fields. Do not import prior scores, class
    % labels or true plant parameters even for baseline reconstruction.
    file=fopen(path,'rt');
    assert(file>=0);
    guard=onCleanup(@() fclose(file));
    names=split(string(fgetl(file)),',')';
    wanted=["trace_id" "mode" "channels" "method" "ratio_hat" "hz_hat"];
    assert(numel(names)==16 && all(ismember(wanted,names)));
    opt=delimitedTextImportOptions('NumVariables',16);
    opt.Delimiter=',';
    opt.DataLines=[2 Inf];
    opt.VariableNames=cellstr(names);
    opt=setvartype(opt,1:16,'string');
    opt=setvartype(opt,{'ratio_hat','hz_hat'},'double');
    opt.SelectedVariableNames=cellstr(wanted);
    f=readtable(path,opt);
    assert(height(f)==1536 && width(f)==6 && all(f.method=="refined"));
    assert(all(ismember(string(f.Properties.VariableNames),wanted)));
    assert(all(f.ratio_hat>=.5-1e-10 & f.ratio_hat<=1+1e-10));
    assert(all(f.hz_hat>=130-1e-10 & f.hz_hat<=290+1e-10));
end

function [q,v,count,gate]=startingFit(past,Ts)
    % Offline initial-state estimate at the start of the observed history.
    % Source samples 0..11 ms may be received later but always before cut.
    n=size(past,3);
    cmd=reshape(past(:,1,:),[],n);
    measured=reshape(past(:,2,:),[],n);
    age=reshape(past(:,3,:),[],n)/Ts;
    assert(all(age>=0 & abs(age-round(age))<1e-4,'all'));
    ticks=(0:size(past,1)-1)'-round(age);
    assert(all(diff(ticks,1,1)>=0,'all'));
    fresh=[true(1,n);diff(ticks,1,1)>0];
    use=fresh & ticks>=0 & ticks<12;
    count=sum(use,1);
    q=cmd(1,:); v=zeros(1,n);
    initial=cmd(1:12,:);
    gate=(max(initial,[],1)-min(initial,[],1))>0.0005 & count>=3;
    for j=1:n
        if gate(j)
            rows=use(:,j);
            line=[ones(count(j),1) Ts*ticks(rows,j)]\measured(rows,j);
            q(j)=line(1); v(j)=line(2);
        end
    end
end

function value=propagate(p,cmd,ratio,hz,q,v,gate)
    % Specialized version of the default AS-006E plant with nonzero starts.
    % The delayed command before the first available tick is held at cmd(1).
    assert(p.delay==1 && p.controller=="backcalc" && p.friction=="bristle" && ...
        p.elastic && p.gap>0 && p.thermal && p.sub==16);
    n=size(cmd,2);
    a=cmd(1,:);
    z=zeros(1,n);
    angle=[a q q];
    speed=[z v v];
    u=repmat(cmd,1,3);
    J=p.Jref*repmat(ratio,1,3);
    gain=2*pi*repmat(hz,1,3);
    innerP=gain*p.L;
    innerI=gain*p.R;
    prior=[false(1,2*n) gate];
    frictionLimit=p.Fc+(p.Fs-p.Fc)*exp(-(speed/p.vs).^2);
    bristle=prior.*frictionLimit.*tanh(speed/p.smooth)/p.sigma;
    current=prior.*(p.sigma*bristle+p.b*speed)/p.K;
    outer=prior.*(p.K*current+p.kd*speed-p.kp*(u(1,:)-angle));
    inner=prior.*(p.R*current+p.K*speed);
    x=[current;angle;speed;angle;speed;bristle;zeros(1,3*n);current];
    dt=p.Ts/p.sub;
    period=p.Ts/4;
    value=zeros(200,3*n,2);
    for k=1:size(u,1)
        e=u(max(1,k-1),:)-x(2,:);
        raw=p.kp*e-p.kd*x(3,:)+outer;
        target=min(p.uMax,max(-p.uMax,raw));
        outputRow=k-size(u,1)+200;
        if outputRow>0
            value(outputRow,:,1)=x(4,:);
            value(outputRow,:,2)=shaft(x,p);
        end
        if k==size(u,1)
            break
        end
        demand=target/p.K;
        for tick=1:4
            diffI=demand-x(8,:);
            before=innerP.*diffI+inner;
            voltage=min(p.vMax,max(-p.vMax,before));
            inner=inner+period*(innerI.*diffI+900*(voltage-before));
            for step=1:4
                r1=rate(x,voltage,J,p);
                r2=rate(x+dt/2*r1,voltage,J,p);
                r3=rate(x+dt/2*r2,voltage,J,p);
                r4=rate(x+dt*r3,voltage,J,p);
                x=x+dt/6*(r1+2*r2+2*r3+r4);
            end
        end
        outer=outer+p.Ts*(p.ki*e+p.aw*(target-raw));
    end
    value=permute(reshape(value,200,n,3,2),[1 2 4 3]);
    assert(all(isfinite(value),'all'));
end

function torque=shaft(x,p)
    d=x(2,:)-x(4,:);
    gate=tanh(d/p.gap);
    torque=p.spring*(d-p.gap*gate)+p.damper*gate.^2.*(x(3,:)-x(5,:));
end

function dx=rate(x,V,J,p)
    i=x(1,:); v=x(3,:); z=x(6,:);
    R=p.R*(1+p.alpha*x(7,:));
    di=(V-R.*i-p.K*v)/p.L;
    limit=p.Fc+(p.Fs-p.Fc)*exp(-(v/p.vs).^2);
    dz=v-abs(v).*p.sigma.*z./limit;
    tau=shaft(x,p);
    dv=(p.K*i-(p.b*v+p.sigma*z)-tau)/p.Ja;
    dt=(R.*i.^2-p.cool*x(7,:))/p.heat;
    dx=[di;v;dv;x(5,:);tau./J;dz;dt;(i-x(8,:))/80e-6];
end

function scoreWarm(root,folder,runs,clocks,modes,channels)
    % Future labels are opened after all 24 forecast arrays are frozen.
    ref=load(fullfile(folder,'truth.mat'),'truth','meta');
    meta=ref.meta(:,{'trace_id','pair_id','parent_id','moving','strong', ...
        'order_only','truth_sha256','local_column','split'});
    assert(all(meta.split=="val") && isequal(meta.local_column,(1:384)'));
    assert(isequal(ascope.wavehash(ref.truth),meta.truth_sha256));
    assert(isequal(size(ref.truth),[200 3 384]));
    paired={'pair_id','parent_id','moving','strong','order_only'};
    assert(isequal(meta(1:2:end,paired),meta(2:2:end,paired)));
    assert(numel(unique(meta.parent_id))==96 && numel(unique(meta.pair_id))==192);
    truth=permute(double(ref.truth(:,[1 3],:)),[1 3 2]);
    methods=["reset" "angle_speed" "motion_prior"];
    segments=["rest" "moving" "all"]; groups=["overall" "strong" "weak"];
    tr={}; pairs={}; stats={};
    for mode=1:2
        for ch=1:2
            base=rmse(runs{1,mode,ch}.value(:,:,:,1),truth);
            for h=1:2
                obj=runs{h,mode,ch};
                assert(isequal(meta.trace_id,obj.identifier));
                for j=1:3
                    err=rmse(obj.value(:,:,:,j),truth);
                    a=meta(:,[{'trace_id'} paired]);
                    a.history_ms=repmat(clocks(h),384,1);
                    a.mode=repmat(modes(mode),384,1);
                    a.channels=repmat(channels(ch),384,1);
                    a.method=repmat(methods(j),384,1);
                    a.fresh=obj.count';
                    a.warm_start=(j~=1) & obj.gate';
                    a.q_rmse_rad=err(:,1);
                    a.tau_rmse_Nm=err(:,2);
                    tr{end+1}=a; %#ok<AGROW>
                    b=a(1:2:end,[paired {'history_ms','mode','channels','method'}]);
                    assert(isequal(a.warm_start(1:2:end),a.warm_start(2:2:end)));
                    b.warm_start=a.warm_start(1:2:end);
                    b.q_rmse_rad=pairAvg(err(:,1));
                    b.tau_rmse_Nm=pairAvg(err(:,2));
                    b.q_change_rad=b.q_rmse_rad-pairAvg(base(:,1));
                    b.tau_change_Nm=b.tau_rmse_Nm-pairAvg(base(:,2));
                    pairs{end+1}=b; %#ok<AGROW>
                    for s=1:3
                        for k=1:3
                            use=((s==3) | (b.moving==(s==2))) & ...
                                ((k==1) | (b.strong==(k==2)));
                            g=b(use,:);
                            n=height(g);
                            q=sort(g.q_rmse_rad);
                            tau=sort(g.tau_rmse_Nm);
                            assert(n>0 && n==numel(unique(g.pair_id)));
                            stats{end+1}=table(clocks(h),modes(mode),channels(ch),methods(j), ...
                                segments(s),groups(k),n,nnz(g.warm_start),mean(q),mean(tau), ...
                                q(ceil(.95*n)),tau(ceil(.95*n)),q(end),tau(end), ...
                                mean(g.q_change_rad),mean(g.tau_change_Nm), ...
                                nnz(g.q_change_rad < -1e-12),nnz(g.q_change_rad>1e-12), ...
                                nnz(g.tau_change_Nm < -1e-12),nnz(g.tau_change_Nm>1e-12), ...
                                'VariableNames',{'history_ms','mode','channels','method', ...
                                'start','group','pairs','warm_pairs','mean_q_rad','mean_tau_Nm', ...
                                'p95_q_rad','p95_tau_Nm','max_q_rad','max_tau_Nm', ...
                                'q_change_rad','tau_change_Nm','q_wins','q_losses', ...
                                'tau_wins','tau_losses'}); %#ok<AGROW>
                        end
                    end
                end
            end
        end
    end
    summary=vertcat(stats{:});
    t=vertcat(tr{:}); b=vertcat(pairs{:});
    assert(height(t)==9216 && height(b)==4608 && height(summary)==216);
    out=fullfile(root,'results');
    writetable(t,fullfile(out,'joint_warm_traces.csv'));
    writetable(b,fullfile(out,'joint_warm_pairs.csv'));
    writetable(summary,fullfile(out,'joint_warm_summary.csv'));
    disp(summary(summary.group=="overall" & summary.start=="moving", ...
        {'history_ms','mode','channels','method','warm_pairs','mean_q_rad', ...
        'mean_tau_Nm','q_wins','tau_wins'}));
end

function values=rmse(y,z)
    values=squeeze(sqrt(mean((y-z).^2,1)));
end

function x=pairAvg(y)
    x=mean(reshape(y,2,[]),1)';
end
