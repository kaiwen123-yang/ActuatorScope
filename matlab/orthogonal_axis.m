% AS-010OD. Same-history 2 x 2 x 2 mechanical and sensor interventions.
% From project root: run('matlab/orthogonal_axis.m')
orthogonalAxis(fileparts(fileparts(mfilename('fullpath'))));

function orthogonalAxis(root)
    started=tic;
    dest=fullfile(root,'local','orth');
    if ~isfolder(dest), mkdir(dest); end
    out=fullfile(root,'results');
    names=["base","gear","filter","both","unseen","unseen_gear","unseen_filter","unseen_both"];
    d=design("confirm",48,8540000,names);
    checkPrior(d,out);
    [m,c,q]=simulate(d,dest,"confirm");
    assert(numel(unique(m.trace_id))==1536 && numel(unique(m.pair_id))==768);
    assert(numel(unique([m.seed;m.obs_seed]))==96 && numel(unique(m.plan_sha256))==48);
    assert(numel(unique([d.probes.raw_plan_sha256;d.probes.plan_sha256]))==864);
    publish(m,fullfile(out,'orth_manifest.csv'));
    publish(d.probes,fullfile(out,'orth_branches.csv'));
    publish(c,fullfile(out,'orth_checks.csv'));
    fprintf('AS-010OD data PASS: 1536 histories, 13824 held executions, %.1f s.\n',toc(started));
    effects(m,d.probes,double(q),names,out);
end

function effects(m,b,q,names,out)
    % Differences of trajectories, BEFORE taking RMS. Interaction is
    % q11 - q10 - q01 + q00, not a difference of four positive norms.
    weights=[-1 1 0 0; -1 0 1 0; 0 0 -1 1; 0 -1 0 1; 1 -1 -1 1];
    what=["gear","filter","gear_with_filter","filter_with_gear","interaction"];
    laws=["bristle","stribeck"];
    rows=cell(10,1); grouped=cell(10,1);
    for law=1:2
        y=zeros(200,192,9,4);
        ref=m(m.source==names(1),:);
        for s=1:4
            ix=m.source==names(4*(law-1)+s);
            r=m(ix,:);
            keys={'parent_id','member','moving','command_sha256','seed','obs_seed', ...
                'plan_sha256','ratio','friction_scale','hz'};
            assert(isequal(r(:,keys),ref(:,keys)));
            y(:,:,:,s)=q(:,ix,:);
        end
        for k=1:5
            d=sum(y.*reshape(weights(k,:),1,1,1,4),4);
            wave=reshape(sqrt(mean(d.^2,1)),192,9);
            relative=zeros(192,8);
            for j=2:9
                keep=(1:200)'>repelem(b.unchanged_ms(j:9:end)',4);
                change=d(:,:,j)-d(:,:,1);
                relative(:,j-1)=sqrt(sum((change.*keep).^2,1)./sum(keep,1))';
            end
            v=[wave(:,1),mean(wave,2),mean(relative,2)];
            v=reshape(mean(reshape(v,4,48,3),1),48,3);
            vars={'original_rad','all_rad','effect_rad'};
            i=(law-1)*5+k;
            rows{i}=[table(repmat(laws(law),48,1),repmat(what(k),48,1),ref.parent_id(1:4:end), ...
                'VariableNames',{'friction','contrast','parent_id'}),array2table(v,'VariableNames',vars)];
            ordered=sort(v,1);
            grouped{i}=[table(laws(law),what(k),48,192,'VariableNames',{'friction','contrast','parents','histories'}), ...
                array2table(mean(v,1),'VariableNames',vars), ...
                array2table(ordered(ceil(.95*48),:),'VariableNames',{'p95_original_rad','p95_all_rad','p95_effect_rad'})];
        end
    end
    publish(vertcat(rows{:}),fullfile(out,'orth_effect_parents.csv'));
    publish(vertcat(grouped{:}),fullfile(out,'orth_effects.csv'));
end

% Preserve the AS-010MD local generator and vectorized source here,
% extending the source definitions without changing its archived script.
function d=design(split,count,base,sources)
    % Reuse only the AS-010D waveform design; discard its trajectory outputs.
    [src,b,x]=ascope.new_domain("orth_"+split,"id",count,base,1);
    cmd=zeros(801,4*count);
    for j=1:count
        ix=4*j+(-3:0);
        r=src(ix(1),:);
        cmd(:,ix)=historyAndReference(RandStream('mt19937ar','Seed',r.seed),r);
    end
    assert(isequal(ascope.wavehash(reshape(single(cmd),801,1,[])),src.command_sha256));
    assert(isequal(single(cmd(401:600,:)),reshape(x.past(:,1,:),200,[])));
    b.domain=[]; b.split(:)=split;
    b.shared_ms=min(200,17*ceil(b.shared_ms/17));
    b.unchanged_ms=min(200,b.shared_ms+1);
    tick=1+17*floor((0:199)'/17);
    b.raw_plan_sha256=ascope.wavehash(reshape(permute(x.plan(:,1:4:end,:),[1 3 2]),200,1,[]));
    b.plan_sha256=ascope.wavehash(reshape(permute(x.plan(tick,1:4:end,:),[1 3 2]),200,1,[]));
    [member,source,parent]=ndgrid(1:4,1:numel(sources),1:count);
    old=4*(parent(:)-1)+member(:);
    m=src(old,:); m.domain=[]; m.split(:)=split; m.local_column=(1:height(m))';
    m.source=reshape(sources(source(:)),[],1);
    m.pair_id=m.pair_id+"_"+m.source;
    m.trace_id=m.pair_id+"_"+m.member;
    s=RandStream('mt19937ar','Seed',base+9000);
    ratio=.55+.68*rand(s,count,1);
    hz=110+210*rand(s,count,1);
    mu=.70+.70*rand(s,count,1);
    m.ratio=ratio(parent(:)); m.hz=hz(parent(:)); m.friction_scale=mu(parent(:));
    assert(height(m)==1536 && numel(unique(m.parent_id))==count);
    assert(isequal(m.pair_id(1:2:end),m.pair_id(2:2:end)));
    assert(isequal(m.parent_id(1:4*numel(sources):end),b.parent_id(1:9:end)));
    d=struct('meta',m,'probes',b,'sources',sources,'command',cmd,'plan',x.plan,'tick',tick);
end

function checkPrior(d,out)
    m=d.meta; plans=[d.probes.raw_plan_sha256;d.probes.plan_sha256];
    for file=["continuous_manifest","new_conditions_manifest","transfer_manifest","factorial_manifest","mismatch_manifest"]
        old=readtable(fullfile(out,file+".csv"),'TextType','string');
        assert(isempty(intersect([m.seed;m.obs_seed],[old.seed;old.obs_seed])));
        assert(isempty(intersect(m.parent_id,old.parent_id)));
        assert(isempty(intersect(m.command_sha256,old.command_sha256)));
        assert(isempty(intersect(plans,old.plan_sha256)));
    end
    for file=["new_conditions_branches","new_held_source","transfer_branches","factorial_branches","mismatch_branches"]
        old=readtable(fullfile(out,file+".csv"),'TextType','string');
        assert(isempty(intersect(plans,old.plan_sha256)));
        if ismember("raw_plan_sha256",string(old.Properties.VariableNames))
            assert(isempty(intersect(plans,old.raw_plan_sha256)));
        end
    end
end

function [m,checks,q]=simulate(d,folder,tag)
    m=d.meta; n=height(m);
    past=zeros(200,8,n,'single'); stress=past;
    plan=zeros(200,n,9,'single'); q=plan; state=zeros(n,5,'single');
    reports=cell(numel(d.sources),1);
    for j=1:numel(d.sources)
        name=d.sources(j);
        mask=find(m.source==name);
        h=m(mask,:); nt=height(h);
        p=ascope.parameters(); p.sub=16; p.inner.sensorTau=80e-6;
        if any(name==["gear","both","unseen_gear","unseen_both"])
            p.spring=.75*p.spring; p.damper=1.2*p.damper; p.gap=1.5*p.gap;
        end
        if any(name==["filter","both","unseen_filter","unseen_both"])
            p.inner.sensorTau=120e-6;
        end
        if startsWith(name,"unseen"), p.friction="stribeck"; end
        assert(p.delay==1 && p.Ts==.001 && p.thermal && p.elastic && p.controller=="backcalc");
        held=d.plan(d.tick,:,:);
        [s,y,cut]=plant(p,h,d.command,held);
        maxDelta=oracle(p,h,d.command,held,s,y,cut);
        q(:,mask,:)=single(y); state(mask,:)=single(cut); plan(:,mask,:)=d.plan;
        for k=2:9
            shared=repelem(d.probes.shared_ms(k:9:end)',4);
            [~,first]=max(held(:,:,k)~=held(:,:,1),[],1);
            assert(isequal(first,shared+1));
            keep=(1:200)'<=shared+1;
            angle=y(:,:,k); original=y(:,:,1);
            assert(isequal(angle(keep),original(keep)));
            assert(all(any(q(:,mask,k)~=q(:,mask,1),1)));
        end
        t=(0:599)'*.001;
        for i=1:nt
            raw=reshape(s(:,i,:),600,4);
            past(:,:,mask(i))=sense(t,raw,h.obs_seed(i),"nominal",d.command(1:600,i));
            stress(:,:,mask(i))=sense(t,raw,h.obs_seed(i),"stress",d.command(1:600,i));
        end
        reports{j}=table(tag,name,nt/4,nt,9*nt,8*nt,p.friction,p.spring,p.damper,p.gap, ...
            p.inner.sensorTau*1e6,maxDelta,'VariableNames',{'dataset','source','parents','histories', ...
            'responses','prefix_checks','friction','spring','damper','gap_rad','sensor_us','replay_max_si'});
        fprintf('%s %s %d histories, public cross-check %.3g.\n',tag,name,nt,maxDelta);
    end
    checks=vertcat(reports{:});
    stride=4*numel(d.sources);
    for data={past,stress}
        z=data{1};
        stamp=double(squeeze(z(:,8,:))); age=double(squeeze(z(:,4,:)));
        assert(all(diff(stamp)>=0,'all') && all(age>=0,'all'));
        assert(max(abs(stamp+age-(400:599)'*.001),[],'all')<1e-6);
        assert(isequal(logical(squeeze(z(2:end,5,:))),diff(stamp)==0));
        for i=2:stride
            assert(isequal(z(:,[4 5 8],1:stride:end),z(:,[4 5 8],i:stride:end)));
            assert(isequal(plan(:,1:stride:end,:),plan(:,i:stride:end,:)));
        end
    end
    assert(isequal(past(:,1,:),stress(:,1,:)));
    m.past_sha256=ascope.wavehash(past);
    m.stress_sha256=ascope.wavehash(stress);
    m.plan_sha256=ascope.wavehash(permute(plan,[1 3 2]));
    m.q_sha256=ascope.wavehash(permute(q,[1 3 2]));
    m.state_sha256=ascope.wavehash(reshape(state',5,1,n));
    inputs=fullfile(folder,tag+"_inputs.mat"); labels=fullfile(folder,tag+"_labels.mat");
    if ~isfile(inputs) && ~isfile(labels)
        save(inputs,'past','stress','plan','-v7');
        save(labels,'q','state','-v7');
    end
    a=load(inputs); b=load(labels);
    assert(numel(fieldnames(a))==3 && numel(fieldnames(b))==2);
    assert(isequal(a.past,past) && isequal(a.stress,stress) && isequal(a.plan,plan));
    assert(isequal(b.q,q) && isequal(b.state,state));
end

function [readings,q,cut]=plant(p,m,cmd,held)
    % Same four PI updates and RK4 substeps as current_loop. Extend the
    % three friction coefficients to a vector, and fork the cut once.
    n=height(m);
    x=zeros(10,n);
    x([2 4],:)=[m.q0';m.q0'];
    readings=zeros(600,n,4);
    config=constants(p,m,1);
    for k=1:600
        readings(k,:,:)=reshape([x(2:3,:);x(8,:);x(7,:)+p.ambient]',1,n,4);
        x=advance(p,x,cmd(max(1,k-1),:),config);
    end
    cut=[x(4:5,:);x(8,:);x(10,:);shaft(p,x)]';
    x=repmat(x,1,9);
    config=constants(p,m,9);
    request=[repmat(cmd(600,:),1,9);double(reshape(held(1:199,:,:),199,[]))];
    q=zeros(200,9*n);
    for k=1:200
        x=advance(p,x,request(k,:),config);
        q(k,:)=x(4,:);
    end
    q=reshape(q,200,n,9);
end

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

function delta=oracle(p,m,cmd,held,s,y,cut)
    % Direct full public simulation for one parent, four traces, nine commands.
    parent=ceil(height(m)/8);
    ix=4*parent+(-3:0);
    scale=m.friction_scale(ix(1));
    p.b=p.b*scale; p.Fc=p.Fc*scale; p.Fs=p.Fs*scale;
    p.inner.hz=m.hz(ix(1));
    c=repmat(cmd(:,ix),1,9); c(601:800,:)=double(reshape(held(:,ix,:),200,[]));
    ref=ascope.current_loop(p,c,repmat(m.ratio(ix)',1,9),repmat(m.q0(ix)',1,9));
    initial=[ref.q(601,:);ref.w(601,:);ref.iSense(601,:);ref.integ(601,:);ref.tau(601,:)]';
    reader=cat(3,ref.a(1:600,:),ref.v(1:600,:),ref.iSense(1:600,:),ref.temp(1:600,:));
    delta=max([max(abs(initial-repmat(cut(ix,:),9,1)),[],'all'), ...
        max(abs(reader-repmat(s(:,ix,:),1,9,1)),[],'all'), ...
        max(abs(ref.q(602:801,:)-reshape(y(:,ix,:),200,[])),[],'all')]);
    assert(delta<1e-10,'Public integrator mismatch.');
end

function z=sense(t,x,seed,mode,u)
    a=ascope.observe(t,x,seed,mode);
    full=[u a.q a.w a.age a.repeat a.i a.temp a.stamp];
    z=single(full(401:600,:));
end

function publish(t,path)
    if ~isfile(path), writetable(t,path); end
    x=readtable(path,'TextType','string','VariableNamingRule','preserve');
    assert(isequal(t.Properties.VariableNames,x.Properties.VariableNames));
    for key=string(t.Properties.VariableNames)
        if isstring(t.(key))
            assert(isequal(t.(key),x.(key)));
        else
            assert(all(abs(double(t.(key))-double(x.(key)))<1e-9));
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
