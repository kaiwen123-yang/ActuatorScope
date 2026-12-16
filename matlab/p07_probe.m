% AS-P07A. Simulate the equal-budget P06 probe menu on the new P07 parents.
% Run from repository root: run('matlab/p07_probe.m').
makeProbes(fileparts(fileparts(mfilename('fullpath'))));

function makeProbes(root)
    folder=fullfile(root,'local','p07');
    if ~isfolder(folder), mkdir(folder); end
    out=fullfile(root,'results');
    old=load(fullfile(root,'local','orth','train_equal.mat'),'plan');
    plan=old.plan;
    expected="f6ddc32c74e7510e82d8345569682c7db3a3e38979fe99b3aab2b3b5d5753302";
    assert(isequal(size(plan),[240 4]) && ascope.wavehash(plan)==expected)
    amplitude=max(abs(double(plan)),[],1);
    squared=.001*sum(double(plan).^2,1);
    variation=sum(abs(diff(double(plan))),1);
    assert(all(amplitude==amplitude(1) & squared==squared(1) & variation==variation(1)));
    assert(find(any(plan~=plan(:,1),2),1)==154);
    names=["base","gear","unseen","unseen_gear"];
    s=RandStream('mt19937ar','Seed',8649000);
    draw=[.55+.68*rand(s,64,1),110+210*rand(s,64,1),.70+.70*rand(s,64,1)];
    m=array2table(repelem(draw,4,1),'VariableNames',{'ratio','hz','friction_scale'});
    m.source=repmat(names',64,1);
    m.parent_id=repelem(compose("P07_%03d",(1:64)'),4);
    n=height(m); obs=repelem(9341000+(1:64)',4);
    past=zeros(240,8,n,4,'single'); stress=past;
    worst=0;
    for name=names
        ix=find(m.source==name);
        p=ascope.parameters(); p.sub=16; p.inner.sensorTau=80e-6;
        if endsWith(name,"gear")
            p.spring=136; p.damper=.238; p.gap=.00075; p.inner.sensorTau=100e-6;
        end
        if startsWith(name,"unseen"), p.friction="stribeck"; end
        [a,b,delta]=calibrate(p,m(ix,:),plan,obs(ix));
        past(:,:,ix,:)=a; stress(:,:,ix,:)=b;
        worst=max(worst,delta);
        fprintf('%s: %d groups, public cross-check %.3g\n',name,numel(ix),delta);
    end
    for data={past,stress}
        z=data{1};
        assert(isequal(z(1:153,:,:,:),repmat(z(1:153,:,:,1),1,1,1,4)));
        assert(isequal(squeeze(z(:,1,:,:)),repmat(reshape(plan,240,1,4),1,n,1)));
        clocks=z(:,[4 5 8],:,:);
        assert(isequal(clocks,repmat(clocks(:,:,:,1),1,1,1,4)));
        assert(isequal(clocks,repelem(clocks(:,:,1:4:end,:),1,1,4,1)));
        stamps=double(squeeze(z(:,8,:,:))); age=double(squeeze(z(:,4,:,:)));
        assert(max(abs(stamps+age-(0:239)'*.001),[],'all')<1e-6 && all(age>=0,'all'));
        assert(isequal(logical(squeeze(z(2:end,5,:,:))),diff(stamps,1,1)==0));
    end
    source=readtable(fullfile(out,'p07_manifest.csv'),'TextType','string');
    assert(height(source)==4*n && all(source.local_column==(1:4*n)'));
    for key=["source","parent_id"]
        assert(isequal(source.(key),repelem(m.(key),4)));
    end
    assert(max(abs(source{:,["ratio","hz","friction_scale"]}-repelem(draw,16,1)),[],'all')<1e-10);
    assert(isempty(intersect(obs,[source.seed;source.obs_seed])));
    report=table((1:n)',m.parent_id,m.source,obs,repmat(68,n,1), ...
        hashes(past),hashes(stress),repmat(expected,n,1), ...
        'VariableNames',{'local_column','parent_id','source','obs_seed','shared_ms', ...
        'past_sha256','stress_sha256','plan_sha256'});
    dest=fullfile(folder,'confirm_probes.mat');
    if ~isfile(dest), save(dest,'past','stress','plan','-v7'); end
    cache=load(dest);
    assert(isequal(cache.past,past) && isequal(cache.stress,stress) && isequal(cache.plan,plan));
    path=fullfile(out,'p07_probe_manifest.csv');
    if ~isfile(path), writetable(report,path); end
    assert(isequal(report,readtable(path,'TextType','string','VariableNamingRule','preserve')));
    fprintf('P07 probes PASS. %d runs, peak %.6g, position square %.8g, variation %.6g, max error %.3g.\n', ...
        n*4,amplitude(1),squared(1),variation(1),worst);
end

% Source integrator and simulated packet adapter reused from equal_probes.m.
function digest=hashes(a)
    digest=ascope.wavehash(reshape(permute(a,[1 2 4 3]),240,32,[]));
end

function [past,stress,delta]=calibrate(p,m,plan,seeds)
    n=height(m);
    input=repelem(double(plan),1,n);
    x=zeros(10,4*n);
    signals=zeros(240,4*n,4);
    c=constants(p,m,4);
    for k=1:240
        signals(k,:,:)=reshape([x(2:3,:);x(8,:);x(7,:)+p.ambient]',1,4*n,4);
        x=advance(p,x,input(max(1,k-1),:),c);
    end
    % Public reference on one parent per source, including all candidates.
    r=ceil(n/2);
    scale=m.friction_scale(r);
    v=p; v.b=p.b*scale; v.Fc=p.Fc*scale; v.Fs=p.Fs*scale; v.inner.hz=m.hz(r);
    ref=ascope.current_loop(v,double(plan),repmat(m.ratio(r),1,4),zeros(1,4));
    delta=max(abs(cat(3,ref.a,ref.v,ref.iSense,ref.temp)-signals(:,r:n:end,:)),[],'all');
    assert(delta<1e-10 && isequal(signals(1:70,:,:),repmat(signals(1:70,1:n,:),1,4,1)));
    past=zeros(240,8,4*n,'single'); stress=past;
    t=(0:239)'*.001;
    for j=1:4*n
        z=reshape(signals(:,j,:),240,4);
        seed=seeds(1+mod(j-1,n));
        past(:,:,j)=observeProbe(t,z,seed,"nominal",input(:,j));
        stress(:,:,j)=observeProbe(t,z,seed,"stress",input(:,j));
    end
    past=reshape(past,240,8,n,4); stress=reshape(stress,240,8,n,4);
end

function out=observeProbe(t,z,seed,profile,u)
    a=ascope.observe(t,z,seed,profile);
    out=single([u a.q a.w a.age a.repeat a.i a.temp a.stamp]);
end

% Reuse AS-010MD's vectorized current loop with a separate, zero-state run.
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
