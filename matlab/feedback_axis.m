% AS-011OF. Ideal simulated feedback only. No hardware or model inference.
% From repository root: run('matlab/feedback_axis.m')
feedbackAxis(fileparts(fileparts(mfilename('fullpath'))));

function feedbackAxis(root)
    folder=fullfile(root,'local','orth');
    out=fullfile(root,'results');
    gains=[-.25 0 .25 .5 .75];
    rows=cell(2,1); splits=["train","confirm"];
    for fold=1:2
        split=splits(fold);
        if fold==1
            src=fullfile(root,'local','mismatch');
            name="mismatch"; count=96; layout=8410000;
            sources=["base","offset"];
        else
            src=folder;
            name="orth"; count=48; layout=8540000;
            sources=["base","gear","filter","both","unseen","unseen_gear","unseen_filter","unseen_both"];
        end
        m=readtable(fullfile(out,name+"_manifest.csv"),'TextType','string');
        m=m(m.split==split,:); n=height(m);
        assert(isequal(m.local_column,(1:n)') && n==4*count*numel(sources));
        assert(isequal(m.source,repmat(repelem(sources',4),count,1)));
        s=load(fullfile(src,split+"_inputs.mat"),'plan','past','stress');
        assert(isequal(ascope.wavehash(s.past),m.past_sha256));
        assert(isequal(ascope.wavehash(s.stress),m.stress_sha256));
        assert(isequal(ascope.wavehash(permute(s.plan,[1 3 2])),m.plan_sha256));
        ref=double(s.plan(:,:,1));
        % Draw parameters again to avoid any parameter drift from CSV rounding.
        g=RandStream('mt19937ar','Seed',layout+9000);
        par=[.55+.68*rand(g,count,1),110+210*rand(g,count,1),.70+.70*rand(g,count,1)];
        par=repelem(par,4*numel(sources),1);
        assert(max(abs(par-[m.ratio m.hz m.friction_scale]),[],'all')<1e-10);
        m.ratio=par(:,1); m.hz=par(:,2); m.friction_scale=par(:,3);
        % The four original histories and reference are shared by all sources.
        first=m(m.source=="base",:);
        command=zeros(801,height(first));
        for j=1:count
            ix=4*j+(-3:0); h=first(ix(1),:);
            command(:,ix)=historyAndReference(RandStream('mt19937ar','Seed',h.seed),h);
        end
        cmdHash=ascope.wavehash(reshape(single(command),801,1,[]));
        q=zeros(200,n,5,'single'); plan=zeros(200,n,5);
        maximum=0;
        for source=sources
            ix=find(m.source==source); h=m(ix,:);
            assert(isequal(h.command_sha256,cmdHash));
            assert(isequal(single(command(601:800,:)),single(ref(:,ix))));
            assert(isequal(single(command(401:600,:)),reshape(s.past(:,1,ix),200,[])));
            p=ascope.parameters(); p.sub=16; p.inner.sensorTau=80e-6;
            if any(source==["gear","both","offset","unseen_gear","unseen_both"])
                p.spring=.75*p.spring; p.damper=1.2*p.damper; p.gap=1.5*p.gap;
            end
            if any(source==["filter","both","offset","unseen_filter","unseen_both"])
                p.inner.sensorTau=120e-6;
            end
            if startsWith(source,"unseen"), p.friction="stribeck"; end
            assert(p.delay==1 && p.Ts==.001 && p.controller=="backcalc" && p.thermal && p.elastic);
            [issued,angle,delta]=control(p,h,command,ref(:,ix),gains);
            plan(:,ix,:)=issued; q(:,ix,:)=single(angle);
            maximum=max(maximum,delta);
        end
        % Only the previously simulated original task is used as a replay check.
        original=originalAngle(fullfile(src,split+"_labels.mat"));
        assert(isequal(q(:,:,2),original));
        assert(isequal(plan(:,:,2),ref(1+17*floor((0:199)'/17),:)));
        assert(isequal(q(1,:,:),repmat(q(1,:,2),1,1,5)));
        assert(all(isfinite(q),'all') && all(isfinite(plan),'all'));
        file=fullfile(folder,"feedback_"+split+".mat");
        if ~isfile(file), save(file,'plan','q','-v7'); end
        cache=load(file);
        assert(numel(fieldnames(cache))==2 && isequal(cache.q,q) && isequal(cache.plan,plan));
        details=m(:,["split","local_column","parent_id","pair_id","trace_id","member","moving","source"]);
        details.reference_sha256=ascope.wavehash(reshape(single(ref),200,1,n));
        details.plan_sha256=hashDouble(permute(plan,[1 3 2]));
        details.q_sha256=ascope.wavehash(permute(q,[1 3 2]));
        rows{fold}=details;
        fprintf('%s %d histories, %d feedback trajectories, public replay max %.4g rad.\n', ...
            split,n,numel(gains)*n,maximum);
        if fold==1
            % Commit the training choice before accessing the confirmation fold.
            costs=reshape(sqrt(mean((double(q)-ref).^2,1)),n,5);
            scores=mean(costs,1)';
            [~,best]=min(scores);
            fixed=table(repmat("train",5,1),(1:5)',gains',repmat(count,5,1),repmat(n,5,1), ...
                scores,(1:5)'==best,'VariableNames',{'split','index','gain','parents','histories', ...
                'mean_rmse_rad','selected'});
            publish(fixed,fullfile(out,'feedback_fixed.csv'));
            fprintf('Training fixed gain: %.2f\n',gains(best));
        end
    end
    publish(vertcat(rows{:}),fullfile(out,'feedback_manifest.csv'));
end

function original=originalAngle(file)
    raw=load(file,'q');
    original=raw.q(:,:,1);
end

function [issued,q,delta]=control(p,m,u,reference,gains)
    n=height(m);
    x=zeros(10,n); x([2 4],:)=[u(1,:);u(1,:)];
    c=constants(p,m,1);
    for k=1:600
        x=advance(p,x,u(max(1,k-1),:),c);
    end
    cut=[x(4:5,:);x(8,:);x(10,:);shaft(p,x)];
    assert(isequal(ascope.wavehash(reshape(single(cut),5,1,[])),m.state_sha256));
    x=repmat(x,1,5); c=constants(p,m,5);
    pending=repmat(u(600,:),1,5);
    k=repelem(gains,n);
    issued=zeros(200,n*5); q=issued;
    for t=0:199
        if mod(t,17)==0
            r=repmat(reference(t+1,:),1,5);
            % Each branch sees its own instantaneous load angle before
            % the pending request is applied to this integration interval.
            desired=r+k.*(r-x(4,:));
        end
        issued(t+1,:)=desired;
        x=advance(p,x,pending,c);
        q(t+1,:)=x(4,:);
        pending=desired;
    end
    q=reshape(q,200,n,5); issued=reshape(issued,200,n,5);
    assert(isequal(issued,issued(1+17*floor((0:199)'/17),:,:)));
    % Verify all updates from logged angles independently of the state loop.
    measured=cat(1,repmat(cut(1,:),1,1,5),q(17:17:187,:,:));
    target=reference(1:17:188,:);
    verify=target+reshape(gains,1,1,5).*(target-measured);
    assert(max(abs(verify-issued(1:17:end,:,:)),[],'all')<1e-14);
    % Full public replay for one parent, four histories and all five gains.
    ix=4*ceil(n/8)+(-3:0);
    scale=m.friction_scale(ix(1));
    p.b=p.b*scale; p.Fc=p.Fc*scale; p.Fs=p.Fs*scale; p.inner.hz=m.hz(ix(1));
    cmd=repmat(u(:,ix),1,5); cmd(601:800,:)=reshape(issued(:,ix,:),200,[]);
    y=ascope.current_loop(p,cmd,repmat(m.ratio(ix)',1,5),cmd(1,:));
    assert(isequal(y.applied(601:800,:),cmd(600:799,:)));
    delta=max(abs(y.q(602:801,:)-reshape(q(:,ix,:),200,[])),[],'all');
    assert(delta<1e-10);
end

function keys=hashDouble(a)
    keys=strings(size(a,3),1);
    sha=java.security.MessageDigest.getInstance('SHA-256');
    [~,~,endian]=computer;
    for j=1:size(a,3)
        v=a(:,:,j);
        if endian=='B', v=swapbytes(v); end
        sha.update(typecast(v(:),'int8'));
        keys(j)=lower(string(reshape(dec2hex(typecast(sha.digest(),'uint8'),2).',1,[])));
    end
end

% Local AS-010MD/OD equations. No changes to archived source scripts.
function c=constants(p,m,reps)
    c.J=p.Jref*repmat(m.ratio',1,reps);
    gain=2*pi*repmat(m.hz',1,reps);
    c.kp=gain*p.L; c.ki=gain*p.R;
    scale=repmat(m.friction_scale',1,reps);
    c.Fs=p.Fs*scale; c.Fc=p.Fc*scale; c.b=p.b*scale;
    c.bristle=p.friction=="bristle";
end

function x=advance(p,x,u,c)
    a=x(1:8,:); inner=x(9,:); outer=x(10,:);
    e=u-a(2,:);
    raw=p.kp*e-p.kd*a(3,:)+outer;
    target=min(p.uMax,max(-p.uMax,raw));
    demand=target/p.K;
    dt=p.Ts/p.sub;
    for j=1:4
        err=demand-a(8,:);
        voltage=c.kp.*err+inner;
        v=min(p.vMax,max(-p.vMax,voltage));
        inner=inner+p.Ts/4*(c.ki.*err+900*(v-voltage));
        for k=1:4
            d1=rate(p,a,v,c);
            d2=rate(p,a+dt/2*d1,v,c);
            d3=rate(p,a+dt/2*d2,v,c);
            d4=rate(p,a+dt*d3,v,c);
            a=a+dt/6*(d1+2*d2+2*d3+d4);
        end
    end
    outer=outer+p.Ts*(p.ki*e+p.aw*(target-raw));
    x=[a;inner;outer];
end

function y=shaft(p,x)
    twist=x(2,:)-x(4,:); gate=tanh(twist/p.gap);
    y=p.spring*(twist-p.gap*gate)+p.damper*gate.^2.*(x(3,:)-x(5,:));
end

function dx=rate(p,x,v,c)
    i=x(1,:); w=x(3,:); z=x(6,:);
    r=p.R*(1+p.alpha*x(7,:));
    di=(v-r.*i-p.K*w)/p.L;
    bound=c.Fc+(c.Fs-c.Fc).*exp(-(w/p.vs).^2);
    fr=c.b.*w;
    if c.bristle
        dz=w-abs(w).*p.sigma.*z./bound;
        fr=fr+p.sigma*z;
    else
        dz=zeros(size(w));
        fr=fr+bound.*tanh(w/p.smooth);
    end
    tau=shaft(p,x);
    dv=(p.K*i-fr-tau)/p.Ja;
    thermal=(r.*i.^2-p.cool*x(7,:))/p.heat;
    dx=[di;w;dv;x(5,:);tau./c.J;dz;thermal;(i-x(8,:))/p.inner.sensorTau];
end

function publish(t,path)
    if ~isfile(path), writetable(t,path); end
    % Validate the actual header and import identifiers as strings. Avoid
    % heuristic header/column typing on long sequences of hex fields.
    lines=readlines(path);
    assert(lines(1)==strjoin(string(t.Properties.VariableNames),","));
    opts=delimitedTextImportOptions('NumVariables',width(t));
    opts.Delimiter=','; opts.DataLines=[2 Inf];
    opts.VariableNames=t.Properties.VariableNames;
    opts=setvartype(opts,1:width(t),'string');
    x=readtable(path,opts);
    assert(height(t)==height(x));
    for key=string(t.Properties.VariableNames)
        if isstring(t.(key))
            assert(isequal(t.(key),x.(key)));
        else
            assert(all(abs(double(t.(key))-str2double(x.(key)))<1e-9));
        end
    end
end

% Replay of the repository's AS-010D local generator, verified by hashes.
function c=historyAndReference(s,h)
    % Same two-tone family and preload ranges as v3, with independent draws.
    q0=.06*(rand(s)-.5);
    if h.strong
        center=.51+.06*rand(s); spread=.06+.03*rand(s);
        shift=.05+.02*rand(s); held=.63+.13*rand(s);
    else
        center=.047+.008*rand(s); spread=.010+.009*rand(s);
        shift=.009+.006*rand(s); held=.044+.020*rand(s);
    end
    n=h.duration;
    levels=center+spread*(2*((0:n-1)'+rand(s,n,1))/n-1);
    a=randperm(s,n); b=randperm(s,n);
    while any(a==b)
        b=randperm(s,n);
    end
    preload=[levels(a) levels(b)];
    if ~h.order_only
        shape=sin(pi*(0:n-1)'/(n-1)).^2;
        shape([1 end])=0;
        preload=preload+(2*(rand(s)>.5)-1)*shift*shape*[1 -1];
    end
    onset=601-h.common-n;
    c=q0*ones(801,4);
    c(onset:onset+n-1,:)=q0-h.reversal_sign*[preload preload];
    c(onset+n:600,:)=q0-h.reversal_sign*held;
    dt=((1:onset-1)'-onset)*.001;
    omega=2*pi*h.entry_hz;
    ramp=min(1,((1:onset-1)'-1)/120);
    lead=h.entry_speed/omega*sin(omega*dt).*(.5-.5*cos(pi*ramp));
    c(1:onset-1,3:4)=q0+[lead lead];
    w=2*pi*([.33 .66]+[.20 .29].*rand(s,1,2));
    v=[.14 .06]+[.13 .09].*rand(s,1,2);
    phi=1.1*(rand(s,1,2)-.5);
    u=q0+h.reversal_sign*((sin((0:200)'*.001*w+phi)-sin(phi))*(v./w)');
    c(601:801,:)=repmat(u,1,4);
end
