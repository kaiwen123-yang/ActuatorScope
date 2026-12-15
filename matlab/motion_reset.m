% AS-009W. Privileged-parameter diagnosis, excluded from ordinary rankings.
% Run from the repository root: run('matlab/motion_reset.m')
motionReset(fileparts(fileparts(mfilename('fullpath'))));

function motionReset(root)
    started=tic;
    folder=fullfile(root,'data','raw','continuous_v3','val');
    p=ascope.parameters();
    p.sub=16;
    [ratio,hz]=givenParameters(folder);
    data=load(fullfile(folder,'signals.mat'),'past','stress','plan');
    visible=double(cat(4,data.past(:,[1 2 4],:),data.stress(:,[1 2 4],:)));
    assert(isequal(size(visible),[200 3 384 2]) && all(isfinite(visible),'all'));
    assert(isequal(visible(:,1,:,1),visible(:,1,:,2)));
    plan=double(data.plan);
    assert(isequal(size(plan),[200 384]) && all(isfinite(plan),'all'));
    methods=["reset","angle","angle_speed","motion_prior","command_prior"];
    clocks=[50 200];
    runs=cell(2,2);
    for k=1:2
        for m=1:2
            past=visible(end-clocks(k)+1:end,:,:,m);
            [q,v,count,commandV]=startingFit(past,p.Ts);
            h=reshape(past(:,1,:),clocks(k),[]);
            cmd=[h;plan;plan(end,:)];
            value=propagate(p,cmd,ratio,hz,q,v,commandV);
            % Verify the custom initial-condition implementation at zero reset.
            if m==1
                p.inner.hz=hz;
                base=ascope.current_loop(p,cmd,ratio,cmd(1,:));
                slot=clocks(k)+(2:201);
                delta=value(:,:,:,1)-cat(3,base.q(slot,:),base.tau(slot,:));
                assert(max(abs(delta),[],'all')<1e-10,'Reset validation failed.');
                fprintf('%d ms: reset maximum difference %.4g\n',clocks(k),max(abs(delta),[],'all'));
            else
                assert(isequal(value(:,:,:,[1 5]),runs{k,1}.value(:,:,:,[1 5])));
            end
            runs{k,m}=struct('value',value,'count',count,'angle',q,'speed',v);
        end
    end
    % Only the scorer accesses the future trajectory and class metadata.
    scoreReset(folder,root,runs,clocks,methods);
    fprintf('AS-009W CPU elapsed %.2f s.\n',toc(started));
end

function [ratio,hz]=givenParameters(folder)
    x=load(fullfile(folder,'truth.mat'),'meta');
    ratio=x.meta.ratio';
    hz=x.meta.hz';
    assert(isequal(size(ratio),size(hz),[1 384]) && all(ratio>0 & hz>0));
end

function [q,v,count,commandV]=startingFit(past,Ts)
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
    fit=[ones(12,1) (0:11)'*Ts]\cmd(1:12,:);
    commandV=fit(2,:);
    for j=1:n
        if count(j)>=3
            rows=use(:,j);
            line=[ones(count(j),1) Ts*ticks(rows,j)]\measured(rows,j);
            q(j)=line(1); v(j)=line(2);
        end
    end
end

function value=propagate(p,cmd,ratio,hz,q,v,commandV)
    % Specialized version of the default AS-006E plant with nonzero starts.
    % The delayed command before the first available tick is held at cmd(1).
    assert(p.delay==1 && p.controller=="backcalc" && p.friction=="bristle" && ...
        p.elastic && p.gap>0 && p.thermal && p.sub==16);
    n=size(cmd,2);
    a=cmd(1,:);
    z=zeros(1,n);
    angle=[a q q q a];
    speed=[z z v v commandV];
    u=repmat(cmd,1,5);
    J=p.Jref*repmat(ratio,1,5);
    gain=2*pi*repmat(hz,1,5);
    innerP=gain*p.L;
    innerI=gain*p.R;
    prior=[false(1,3*n) true(1,2*n)];
    frictionLimit=p.Fc+(p.Fs-p.Fc)*exp(-(speed/p.vs).^2);
    bristle=prior.*frictionLimit.*tanh(speed/p.smooth)/p.sigma;
    current=prior.*(p.sigma*bristle+p.b*speed)/p.K;
    outer=prior.*(p.K*current+p.kd*speed-p.kp*(u(1,:)-angle));
    inner=prior.*(p.R*current+p.K*speed);
    x=[current;angle;speed;angle;speed;bristle;zeros(1,5*n);current];
    dt=p.Ts/p.sub;
    period=p.Ts/4;
    value=zeros(200,5*n,2);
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
    value=permute(reshape(value,200,n,5,2),[1 2 4 3]);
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

function scoreReset(folder,root,runs,clocks,methods)
    ref=load(fullfile(folder,'truth.mat'),'truth','meta');
    meta=ref.meta;
    assert(all(meta.split=="val") && isequal(meta.local_column,(1:384)'));
    assert(isequal(ascope.wavehash(ref.truth),meta.truth_sha256));
    assert(isequal(size(ref.truth),[200 3 384]));
    paired={'pair_id','parent_id','moving','strong','order_only'};
    assert(isequal(meta(1:2:end,paired),meta(2:2:end,paired)));
    assert(numel(unique(meta.parent_id))==96 && numel(unique(meta.pair_id))==192);
    truth=permute(double(ref.truth(:,[1 3],:)),[1 3 2]);
    modes=["nominal" "stress"]; segments=["rest" "moving"];
    groups=["overall" "strong" "weak"];
    tr={}; pairs={}; stats={};
    for h=1:2
        for mode=1:2
            obj=runs{h,mode};
            for method=1:numel(methods)
                err=squeeze(sqrt(mean((obj.value(:,:,:,method)-truth).^2,1)));
                a=meta(:,[{'trace_id'} paired]);
                a.history_ms=repmat(clocks(h),384,1);
                a.mode=repmat(modes(mode),384,1);
                a.method=repmat(methods(method),384,1);
                a.fresh=obj.count';
                a.fitted_angle_rad=obj.angle';
                a.fitted_speed_rad_s=obj.speed';
                a.q_rmse_rad=err(:,1);
                a.tau_rmse_Nm=err(:,2);
                tr{end+1}=a; %#ok<AGROW>
                b=a(1:2:end,[paired {'history_ms','mode','method'}]);
                b.q_rmse_rad=mean(reshape(err(:,1),2,[]),1)';
                b.tau_rmse_Nm=mean(reshape(err(:,2),2,[]),1)';
                pairs{end+1}=b; %#ok<AGROW>
                for segment=1:2
                    for group=1:3
                        sel=b.moving==(segment==2) & ((group==1) | (b.strong==(group==2)));
                        count=sum(sel);
                        q=sort(b.q_rmse_rad(sel));
                        tau=sort(b.tau_rmse_Nm(sel));
                        stats{end+1}=table(clocks(h),modes(mode),methods(method), ...
                            segments(segment),groups(group),count,2*count, ...
                            mean(q),mean(tau),q(ceil(.95*count)),tau(ceil(.95*count)), ...
                            q(end),tau(end),nnz(obj.count(repelem(sel,2))<3), ...
                            'VariableNames',{'history_ms','mode','method','start', ...
                            'group','pairs','traces','mean_q_rad','mean_tau_Nm', ...
                            'p95_q_rad','p95_tau_Nm','max_q_rad','max_tau_Nm', ...
                            'insufficient_fit_samples'}); %#ok<AGROW>
                    end
                end
            end
        end
    end
    summary=vertcat(stats{:});
    assert(height(summary)==120);
    folder=fullfile(root,'results');
    writetable(vertcat(tr{:}),fullfile(folder,'motion_reset_traces.csv'));
    writetable(vertcat(pairs{:}),fullfile(folder,'motion_reset_pairs.csv'));
    writetable(summary,fullfile(folder,'motion_reset_summary.csv'));
    disp(summary(summary.group=="overall" & summary.start=="moving", ...
        {'history_ms','mode','method','mean_q_rad','mean_tau_Nm','p95_q_rad','insufficient_fit_samples'}));
end
