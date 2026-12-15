% AS-010OE. Four possible calibration histories. No task response labels.
% From the project root: run('matlab/equal_probes.m')
equalProbes(fileparts(fileparts(mfilename('fullpath'))));

function equalProbes(root)
    folder=fullfile(root,'local','orth');
    if ~isfolder(folder), mkdir(folder); end
    out=fullfile(root,'results');
    % The supplementary design reuses the exact first four update slots.
    design=load(fullfile(folder,'equal_design.mat'),'suffix');
    suffix=design.suffix;
    assert(isa(suffix,'single') && isequal(size(suffix),[11 4]) && all(isfinite(suffix),'all'));
    updates=[single(repmat([0;7;-7;0],1,4)/1000);suffix];
    plan=updates(1+floor((0:239)'/17),:);
    assert(all(plan(1,:)==0) && isequal(plan(1:68,:),repmat(plan(1:68,1),1,4)));
    assert(isequal(abs(plan),repmat(abs(plan(:,1)),1,4)));
    assert(all(suffix(11,:)==0) && all(sum(suffix>0,1)==5) && all(sum(suffix<0,1)==5));
    assert(all(sum(diff(suffix(1:10,:),1,1)~=0,1)==3));
    first=find(any(plan~=plan(:,1),2),1)-1;
    fprintf('First command difference at %d ms. Identification budget remains 68 ms.\n',first);
    assert(size(unique(plan','rows'),1)==4);
    % Compute at the actual 1 ms hold grid, including the final 2 ms block.
    % This is commanded angle squared over time, not consumed power.
    for from=[1 69]
        u=double(plan(from:end,:));
        energy=.001*sum(u.^2,1);
        peak=max(abs(u),[],1);
        variation=sum(abs(diff([zeros(1,4);u],1,1)),1);
        stats=[energy;peak;variation];
        assert(isequal(stats,repmat(stats(:,1),1,4)));
        fprintf('From tick %d, [rad^2 s, rad, rad] per plan, and suffix digest:\n',from-1);
        disp(stats'); disp(ascope.wavehash(suffix));
    end
    rows=cell(2,1); splits=["train","confirm"];
    for fold=1:2
        split=splits(fold);
        if fold==1
            file='mismatch_manifest.csv'; base=8410000;
            names=["base","offset"]; count=96;
        else
            file='orth_manifest.csv'; base=8540000;
            names=["base","gear","filter","both","unseen","unseen_gear","unseen_filter","unseen_both"];
            count=48;
        end
        source=readtable(fullfile(out,file),'TextType','string');
        source=source(source.split==split,:);
        m=source(1:4:end,:);
        n=height(m);
        assert(n==count*numel(names) && isequal(m.source,repmat(names',count,1)));
        assert(isequal(m.local_column,(1:4:4*n)') && numel(unique(m.parent_id))==count);
        for key=["parent_id","source","ratio","friction_scale","hz"]
            assert(isequal(repelem(m.(key),4),source.(key)));
        end
        % Restore full precision from the task's random stream.
        stream=RandStream('mt19937ar','Seed',base+9000);
        draws=[.55+.68*rand(stream,count,1),110+210*rand(stream,count,1),.70+.70*rand(stream,count,1)];
        values=repelem(draws,numel(names),1);
        assert(max(abs(values-[m.ratio m.hz m.friction_scale]),[],'all')<1e-10);
        m.ratio=values(:,1); m.hz=values(:,2); m.friction_scale=values(:,3);
        obs=repelem(9300000+10000*fold+(1:count)',numel(names));
        assert(isempty(intersect(obs,[m.obs_seed;m.seed])));
        past=zeros(240,8,n,4,'single'); stress=past;
        worst=0;
        for name=names
            ix=find(m.source==name);
            p=ascope.parameters(); p.sub=16; p.inner.sensorTau=80e-6;
            if any(name==["offset","gear","both","unseen_gear","unseen_both"])
                p.spring=.75*p.spring; p.damper=1.2*p.damper; p.gap=1.5*p.gap;
            end
            if any(name==["offset","filter","both","unseen_filter","unseen_both"])
                p.inner.sensorTau=120e-6;
            end
            if startsWith(name,"unseen"), p.friction="stribeck"; end
            [a,b,delta]=calibrate(p,m(ix,:),plan,obs(ix));
            worst=max(worst,delta);
            past(:,:,ix,:)=a; stress(:,:,ix,:)=b;
        end
        for data={past,stress}
            z=data{1};
            assert(isequal(z(1:68,:,:,:),repmat(z(1:68,:,:,1),1,1,1,4)));
            assert(isequal(squeeze(z(:,1,:,:)),repmat(reshape(plan,240,1,4),1,n,1)));
            clocks=z(:,[4 5 8],:,:);
            assert(isequal(clocks,repmat(clocks(:,:,:,1),1,1,1,4)));
            assert(isequal(clocks,repelem(clocks(:,:,1:numel(names):end,:),1,1,numel(names),1)));
            stamps=double(squeeze(z(:,8,:,:))); age=double(squeeze(z(:,4,:,:)));
            assert(max(abs(stamps+age-(0:239)'*.001),[],'all')<1e-6 && all(age>=0,'all'));
            assert(isequal(logical(squeeze(z(2:end,5,:,:))),diff(stamps,1,1)==0));
        end
        old=load(fullfile(folder,split+"_probes.mat"),'past','stress','plan');
        assert(isequal(old.plan(1:68,:),plan(1:68,:)));
        assert(isequal(old.past(1:68,:,:,:),past(1:68,:,:,:)));
        assert(isequal(old.stress(1:68,:,:,:),stress(1:68,:,:,:)));
        for name=["past","stress"]
            current=past;
            if name=="stress", current=stress; end
            prefixData=current(1:first,:,:,:);
            assert(isequal(prefixData,repmat(prefixData(:,:,:,1),1,1,1,4)));
            assert(isequal(old.(name)(:,[4 5 8],:,:),current(:,[4 5 8],:,:)));
        end
        rows{fold}=table(m.split,(1:n)',m.parent_id,m.source,obs,repmat(68,n,1), ...
            hashes(past),hashes(stress),repmat(ascope.wavehash(plan),n,1), ...
            'VariableNames',{'split','local_column','parent_id','source','obs_seed','shared_ms', ...
            'past_sha256','stress_sha256','plan_sha256'});
        dest=fullfile(folder,split+"_equal.mat");
        if ~isfile(dest), save(dest,'past','stress','plan','-v7'); end
        cache=load(dest);
        assert(numel(fieldnames(cache))==3 && isequal(cache.past,past) && ...
            isequal(cache.stress,stress) && isequal(cache.plan,plan));
        fprintf('%s: %d groups, %d simulated candidate histories, cross-check %.3g.\n', ...
            split,n,4*n,worst);
    end
    report=vertcat(rows{:});
    assert(height(report)==576 && numel(unique(report.obs_seed))==144);
    path=fullfile(out,'equal_manifest.csv');
    if ~isfile(path), writetable(report,path); end
    assert(isequal(report,readtable(path,'TextType','string','VariableNamingRule','preserve')));
end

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
