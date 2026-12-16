% AS-P07D. Independent single-axis simulation, ideal PI/PD feedback.
% From repository root: run('matlab/p07_axis.m'). No model or device I/O.
p07Axis(fileparts(fileparts(mfilename('fullpath'))));

function p07Axis(root)
    started=tic;
    out=fullfile(root,'results');
    folder=fullfile(root,'local','p07');
    if ~isfolder(folder), mkdir(folder); end
    gains=[0 .20 .40 .60 .85];
    names=["base","gear","unseen","unseen_gear"];
    [m,command,ref]=design(names);
    n=height(m);
    assert(n==1024 && numel(unique(m.parent_id))==64 && numel(unique(m.trace_id))==n);
    assert(numel(unique(m.pair_id))==512 && isequal(m.pair_id(1:2:end),m.pair_id(2:2:end)));
    assert(isequal(m.member,repmat(["A";"B"],512,1)));
    assert(isequal(m.moving,repmat([false;false;true;true],256,1)));
    assert(isequal(m.local_column,(1:n)') && isequal(m.source,repmat(repelem(names',4),64,1)));
    m.command_sha256=ascope.wavehash(reshape(single(command),600,1,[]));
    m.reference_sha256=ascope.wavehash(reshape(ref,200,1,[]));
    assert(numel(unique(m.reference_sha256))==64 && numel(unique(m.command_sha256))==256);
    checkPrior(m,out);
    q=zeros(200,n,2,5,'single');
    plan=zeros(200,n,2,5);
    past=zeros(200,8,n,'single'); stress=past;
    times=(0:599)'*.001;
    for source=names
        ix=find(m.source==source); h=m(ix,:);
        p=ascope.parameters(); p.sub=16; p.inner.sensorTau=80e-6;
        if endsWith(source,"gear")
            p.spring=136; p.damper=.238; p.gap=.00075; p.inner.sensorTau=100e-6;
        end
        if startsWith(source,"unseen"), p.friction="stribeck"; end
        assert(p.Ts==.001 && p.delay==1 && p.thermal && p.elastic && p.controller=="backcalc");
        [s,issued,angle,delta]=runFeedback(p,h,command(:,ix),double(ref(:,ix)),gains);
        q(:,ix,:,:)=single(angle);
        plan(:,ix,:,:)=issued;
        for j=1:height(h)
            raw=reshape(s(:,j,:),600,4);
            past(:,:,ix(j))=sense(times,raw,h.obs_seed(j),"nominal",command(:,ix(j)));
            stress(:,:,ix(j))=sense(times,raw,h.obs_seed(j),"stress",command(:,ix(j)));
        end
        fprintf('%s: %d histories, %d feedback runs, public max delta %.4g.\n', ...
            source,height(h),10*height(h),delta);
    end
    assert(isequal(q(:,:,1,1),q(:,:,2,1)) && isequal(plan(:,:,1,1),plan(:,:,2,1)));
    assert(isequal(plan(:,:,1,1),double(ref(1+17*floor((0:199)'/17),:))));
    assert(isequal(q(1,:,:,:),repmat(q(1,:,1,1),1,1,2,5)));
    assert(all(isfinite(plan),'all') && all(isfinite(q),'all'));
    assert(isequal(single(command(401:600,:)),reshape(past(:,1,:),200,n),reshape(stress(:,1,:),200,n)));
    first=1+16*floor((0:n-1)/16);
    assert(isequal(ref,ref(:,first)));
    for data={past,stress}
        z=data{1};
        stamp=double(squeeze(z(:,8,:))); age=double(squeeze(z(:,4,:)));
        assert(all(diff(stamp)>=0,'all') && all(age>=0,'all'));
        assert(max(abs(stamp+age-(400:599)'*.001),[],'all')<1e-6);
        assert(isequal(logical(squeeze(z(2:end,5,:))),diff(stamp)==0));
        assert(isequal(z(:,[4 5 8],:),z(:,[4 5 8],first)));
    end
    m.past_sha256=ascope.wavehash(past);
    m.stress_sha256=ascope.wavehash(stress);
    m.q_sha256=ascope.wavehash(reshape(permute(q,[1 3 4 2]),200,10,n));
    m.plan_sha256=hashDouble(reshape(permute(plan,[1 3 4 2]),200,10,n));
    inputs=fullfile(folder,'confirm_inputs.mat'); labels=fullfile(folder,'confirm_labels.mat');
    if ~isfile(inputs) && ~isfile(labels)
        save(inputs,'past','stress','ref','-v7');
        save(labels,'q','plan','-v7');
    end
    a=load(inputs); b=load(labels);
    assert(numel(fieldnames(a))==3 && isequal(a.past,past) && isequal(a.stress,stress) && isequal(a.ref,ref));
    assert(numel(fieldnames(b))==2 && isequal(b.q,q) && isequal(b.plan,plan));
    publish(m,fullfile(out,'p07_manifest.csv'));
    fprintf('AS-P07D source PASS: %d histories, %d feedback runs in %.1f s.\n',n,n*10,toc(started));
end

function [m,u,ref]=design(names)
    layout=RandStream('mt19937ar','Seed',8640000);
    [sg,strong,pre,tail]=ndgrid([-1 1],[0 1],[10 18 26 34],[7 9 11 13]);
    cells=[sg(:),strong(:),pre(:),tail(:)];
    cells=cells(randperm(layout,64),:);
    seeds=8640000+randperm(layout,4000,64)';
    stream=RandStream('mt19937ar','Seed',8649000);
    rho=.55+.68*rand(stream,64,1);
    hz=110+210*rand(stream,64,1);
    mu=.70+.70*rand(stream,64,1);
    [ab,motion,src,parent]=ndgrid(1:2,0:1,1:4,1:64);
    pid=parent(:); n=numel(pid);
    parent_id=compose("P07_%03d",pid);
    source=reshape(names(src(:)),[],1);
    member=repmat(["A";"B"],n/2,1); moving=logical(motion(:));
    pair_id=parent_id+"_"+source+"_rest";
    pair_id(moving)=parent_id(moving)+"_"+source(moving)+"_moving";
    trace_id=pair_id+"_"+member;
    m=table(repmat("confirm",n,1),(1:n)',parent_id,source,pair_id,trace_id,member,moving, ...
        seeds(pid),seeds(pid)+500000,cells(pid,1),logical(cells(pid,2)),cells(pid,3),cells(pid,4), ...
        rho(pid),hz(pid),mu(pid),'VariableNames',{'split','local_column','parent_id','source', ...
        'pair_id','trace_id','member','moving','seed','obs_seed','reversal_sign','strong', ...
        'duration','common','ratio','hz','friction_scale'});
    command=zeros(600,4,64); references=zeros(200,64);
    for j=1:64
        s=RandStream('mt19937ar','Seed',seeds(j));
        [command(:,:,j),references(:,j)]=wave(s,cells(j,:));
    end
    u=reshape(command,600,[]);
    u=u(:,4*(pid-1)+2*motion(:)+ab(:));
    ref=single(references(:,pid));
end

function [u,ref]=wave(s,layout)
    sg=layout(1); n=layout(3); tail=layout(4);
    q0=.06*(rand(s)-.5);
    if layout(2)
        full=.31+.15*rand(s); hold=.37+.15*rand(s);
    else
        full=.06+.023*rand(s); hold=.048+.017*rand(s);
    end
    % Same sample multiset, mirrored early/late peaks, then a constant tail.
    t=(1:n)'/(n+1);
    pivot=.18+.18*rand(s);
    z=min(t/pivot,(1-t)/(1-pivot));
    a=.20+.80*z.^2.*(3-2*z);
    preload=q0-sg*full*[a flipud(a)];
    onset=601-n-tail;
    u=q0*ones(600,4);
    u(onset:onset+n-1,:)=[preload preload];
    u(onset+n:600,:)=q0-sg*hold;
    % Smoothly started chirp returning to the original target at preload.
    dt=((1:onset-1)'-onset)*.001;
    freq=.9+.6*rand(s); sweep=.35+.6*rand(s);
    speed=(2*(rand(s)>.5)-1)*(.35+.6*rand(s));
    ramp=.5-.5*cos(pi*min(1,(0:onset-2)'/120));
    lead=speed/(2*pi*freq)*sin(2*pi*freq*dt+pi*sweep*dt.^2).*ramp;
    u(1:onset-1,3:4)=q0+[lead lead];
    assert(isequal(u(601-tail:end,1),u(601-tail:end,2)));
    % Two internal reversals, zero slope at all knots.
    knots=[0 randi(s,[48 74]) randi(s,[120 150]) 200];
    points=q0+sg*[0 .012+.018*rand(s) -(.010+.014*rand(s)) .004+.008*rand(s)];
    ref=zeros(200,1);
    for j=1:3
        ix=(knots(j)+1):knots(j+1);
        z=((ix-1)'-knots(j))/(knots(j+1)-knots(j));
        ref(ix)=points(j)+(points(j+1)-points(j))*z.^2.*(3-2*z);
    end
    assert(ref(1)==q0 && nnz(diff(sign(diff(single(ref))))~=0)==2);
end

function checkPrior(m,out)
    assert(numel(unique([m.seed;m.obs_seed]))==128);
    for file=["continuous_manifest","new_conditions_manifest","transfer_manifest", ...
              "factorial_manifest","mismatch_manifest","orth_manifest"]
        old=readtable(fullfile(out,file+".csv"),'TextType','string');
        assert(isempty(intersect([m.seed;m.obs_seed],[old.seed;old.obs_seed])));
        assert(isempty(intersect(m.parent_id,old.parent_id)));
        assert(isempty(intersect(m.reference_sha256,old.plan_sha256)));
    end
    for file=["new_conditions_branches","new_held_source","transfer_branches", ...
              "factorial_branches","mismatch_branches","orth_branches"]
        old=readtable(fullfile(out,file+".csv"),'TextType','string');
        assert(isempty(intersect(m.reference_sha256,old.plan_sha256)));
        if ismember("raw_plan_sha256",string(old.Properties.VariableNames))
            assert(isempty(intersect(m.reference_sha256,old.raw_plan_sha256)));
        end
    end
end

function [readings,issued,q,delta]=runFeedback(p,m,u,ref,gains)
    n=height(m);
    x=zeros(10,n); x([2 4],:)=[u(1,:);u(1,:)];
    c=constants(p,m,1);
    readings=zeros(600,n,4);
    for k=1:600
        readings(k,:,:)=reshape([x(2:3,:);x(8,:);x(7,:)+p.ambient]',1,n,4);
        x=advance(p,x,u(max(1,k-1),:),c);
    end
    cut=x(4,:);
    x=repmat(x,1,10); c=constants(p,m,10);
    k=repelem(gains,2*n);
    isPI=repmat([true(1,n) false(1,n)],1,5);
    accum=zeros(1,10*n); previous=accum;
    pending=repmat(u(600,:),1,10);
    issued=zeros(200,10*n); q=issued;
    for t=0:199
        if mod(t,17)==0
            r=repmat(ref(t+1,:),1,10);
            e=r-x(4,:);
            accum=accum+e;
            correction=e+.55*(e-previous);
            correction(isPI)=e(isPI)+.075*accum(isPI);
            previous=e;
            desired=r+k.*correction;
        end
        issued(t+1,:)=desired;
        x=advance(p,x,pending,c);
        q(t+1,:)=x(4,:);
        pending=desired;
    end
    q=reshape(q,200,n,2,5); issued=reshape(issued,200,n,2,5);
    assert(isequal(issued,issued(1+17*floor((0:199)'/17),:,:,:)));
    % Verify the two memory recurrences from the sampled trajectories.
    measured=cat(1,repmat(cut,1,1,2,5),q(17:17:187,:,:,:));
    target=ref(1:17:188,:);
    err=target-measured;
    correction=err+.55*diff(cat(1,zeros(1,n,2,5),err),1,1);
    correction(:,:,1,:)=err(:,:,1,:)+.075*cumsum(err(:,:,1,:),1);
    check=target+reshape(gains,1,1,1,5).*correction;
    assert(max(abs(check-issued(1:17:188,:,:,:)),[],'all')<1e-14);
    % Full public replay: one complete parent per source.
    ix=4*ceil(n/8)+(-3:0);
    scale=m.friction_scale(ix(1));
    p.b=p.b*scale; p.Fc=p.Fc*scale; p.Fs=p.Fs*scale; p.inner.hz=m.hz(ix(1));
    commands=[repmat(u(:,ix),1,10);reshape(issued(:,ix,:,:),200,[]);zeros(1,40)];
    actual=ascope.current_loop(p,commands,repmat(m.ratio(ix)',1,10),commands(1,:));
    assert(isequal(actual.applied(601:800,:),commands(600:799,:)));
    delta=max(abs(actual.q(602:801,:)-reshape(q(:,ix,:,:),200,[])),[],'all');
    assert(delta<1e-10);
end

function z=sense(t,x,seed,mode,u)
    a=ascope.observe(t,x,seed,mode);
    full=[u a.q a.w a.age a.repeat a.i a.temp a.stamp];
    z=single(full(401:600,:));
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
    lines=readlines(path);
    assert(lines(1)==strjoin(string(t.Properties.VariableNames),","));
    opts=delimitedTextImportOptions('NumVariables',width(t));
    opts.Delimiter=','; opts.DataLines=[2 Inf];
    opts.VariableNames=t.Properties.VariableNames;
    x=readtable(path,setvartype(opts,1:width(t),'string'));
    assert(height(t)==height(x));
    for key=string(t.Properties.VariableNames)
        if isstring(t.(key))
            assert(isequal(t.(key),x.(key)));
        else
            assert(all(abs(double(t.(key))-str2double(x.(key)))<1e-9));
        end
    end
end
