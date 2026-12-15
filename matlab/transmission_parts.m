% AS-010OX. Post-hoc, simulated transmission contrasts on AS-010OD histories.
% From repository root: run('matlab/transmission_parts.m')
components(fileparts(fileparts(mfilename('fullpath'))));

function components(root)
    out=fullfile(root,'results');
    h=readtable(fullfile(out,'orth_manifest.csv'),'TextType','string');
    x=load(fullfile(root,'local','orth','confirm_inputs.mat'),'plan');
    assert(isequal(ascope.wavehash(permute(x.plan,[1 3 2])),h.plan_sha256));
    b=readtable(fullfile(out,'orth_branches.csv'),'TextType','string');
    ref=h(h.source=="base",:);
    u=zeros(801,192);
    for j=1:48
        ix=4*j+(-3:0); r=ref(ix(1),:);
        u(:,ix)=historyAndReference(RandStream('mt19937ar','Seed',r.seed),r);
    end
    assert(isequal(ascope.wavehash(reshape(single(u),801,1,[])),ref.command_sha256));
    g=RandStream('mt19937ar','Seed',8549000);
    params=[.55+.68*rand(g,48,1),110+210*rand(g,48,1),.70+.70*rand(g,48,1)];
    params=repelem(params,4,1);
    assert(max(abs(params-[ref.ratio ref.hz ref.friction_scale]),[],'all')<1e-10);
    ref.q0=u(1,:)'; ref.ratio=params(:,1); ref.hz=params(:,2); ref.friction_scale=params(:,3);
    held=x.plan(1+17*floor((0:199)'/17),h.source=="base",:);
    names=["base","gear";"unseen","unseen_gear"];
    treatments=["stiffness","damper","gap","gear","nonadditive"];
    rows=cell(10,1); groups=cell(10,1);
    for law=1:2
        values=zeros(200,192,9,5);
        for k=1:5
            p=ascope.parameters(); p.sub=16; p.inner.sensorTau=80e-6;
            if law==2, p.friction="stribeck"; end
            if k==2 || k==5, p.spring=.75*p.spring; end
            if k==3 || k==5, p.damper=1.2*p.damper; end
            if k==4 || k==5, p.gap=1.5*p.gap; end
            [s,y,cut]=plant(p,ref,u,held);
            delta=oracle(p,ref,u,held,s,y,cut);
            fprintf('%s case %d, public discrepancy %.3g.\n',p.friction,k,delta);
            if k==1 || k==5
                expected=h.q_sha256(h.source==names(law,1+(k==5)));
                assert(isequal(ascope.wavehash(single(permute(y,[1 3 2]))),expected));
            end
            for j=2:9
                unchanged=(1:200)'<=repelem(b.unchanged_ms(j:9:end)',4);
                q=y(:,:,j); original=y(:,:,1);
                assert(isequal(q(unchanged),original(unchanged)));
            end
            values(:,:,:,k)=double(single(y));
        end
        changes=values(:,:,:,2:5)-values(:,:,:,1);
        changes(:,:,:,5)=changes(:,:,:,4)-sum(changes(:,:,:,1:3),4);
        for k=1:5
            d=changes(:,:,:,k);
            wave=reshape(sqrt(mean(d.^2,1)),192,9);
            relative=zeros(192,8);
            for j=2:9
                mask=(1:200)'>repelem(b.unchanged_ms(j:9:end)',4);
                effect=d(:,:,j)-d(:,:,1);
                relative(:,j-1)=sqrt(sum((effect.*mask).^2,1)./sum(mask,1))';
            end
            metric=[wave(:,1),mean(wave,2),mean(relative,2)];
            parent=reshape(mean(reshape(metric,4,48,3),1),48,3);
            vars={'original_rad','all_rad','effect_rad'};
            i=5*(law-1)+k;
            rows{i}=[table(repmat(p.friction,48,1),repmat(treatments(k),48,1),ref.parent_id(1:4:end), ...
                'VariableNames',{'friction','contrast','parent_id'}),array2table(parent,'VariableNames',vars)];
            ordered=sort(parent,1);
            groups{i}=[table(p.friction,treatments(k),48,192,'VariableNames',{'friction','contrast','parents','histories'}), ...
                array2table(mean(parent,1),'VariableNames',vars), ...
                array2table(ordered(46,:),'VariableNames',{'p95_original_rad','p95_all_rad','p95_effect_rad'})];
        end
    end
    writetable(vertcat(rows{:}),fullfile(out,'transmission_parents.csv'));
    writetable(vertcat(groups{:}),fullfile(out,'transmission_parts.csv'));
end

% Local vectorized solver and command replay from the AS-010OD source.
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
