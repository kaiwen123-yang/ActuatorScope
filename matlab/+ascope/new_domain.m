function [h,probes,signals,q]=new_domain(split,domain,count,seedBase,period)
    % Reconstruct AS-010D exactly. In AS-010Z only the post-cut
    % requests change, matching the single-precision recorded plan.
    assert(ismember(period,[1 17]));
    % Each group of 24 crosses direction, strength, common tail and order.
    ood=domain=="ood";
    g=RandStream('mt19937ar','Seed',seedBase);
    [signs,strong,common,order]=ndgrid([-1 1],[0 1],[6 10 14],[0 1]);
    cells=repmat([signs(:),strong(:),common(:),order(:)],count/24,1);
    cells=cells(randperm(g,count),:);
    durations=repmat([4;8;16;24],count/4,1);
    durations=durations(randperm(g,count));
    seeds=seedBase+randperm(g,4000,count)';
    names=upper(split)+"_"+upper(domain)+"_"+compose("%03d",(1:count)');
    n=4*count;
    parent_id=repelem(names,4);
    moving=repmat([false;false;true;true],count,1);
    member=repmat(["A";"B";"A";"B"],count,1);
    pair_id=parent_id+"_rest"; pair_id(moving)=parent_id(moving)+"_moving";
    trace_id=pair_id+"_"+member;
    h=table(repmat(split,n,1),zeros(n,1),parent_id,pair_id,trace_id,member,moving, ...
        repmat(domain,n,1),repelem(seeds,4),repelem(seeds+500000,4), ...
        repelem(cells(:,1),4),logical(repelem(cells(:,2),4)),repelem(durations,4), ...
        repelem(cells(:,3),4),logical(repelem(cells(:,4),4)), ...
        'VariableNames',{'split','local_column','parent_id','pair_id','trace_id','member', ...
        'moving','domain','seed','obs_seed','reversal_sign','strong','duration','common','order_only'});
    if ood
        rho=1.04+.31*rand(g,count,1);
        high=mod((cells(:,1)>0)+cells(:,2)+cells(:,4),2)==1;
        hz=95+35*rand(g,count,1);
        hz(high)=290+50*rand(g,nnz(high),1);
        assert(nnz(hz<130)==count/2 && nnz(hz>290)==count/2);
        assert(all(rho>1.04 & rho<1.35) && all((hz>95 & hz<130) | (hz>290 & hz<340)));
    else
        rho=.52+.46*rand(g,count,1);
        hz=140+140*rand(g,count,1);
        assert(all(rho>.52 & rho<.98) && all(hz>140 & hz<280));
    end
    h.ratio=repelem(rho,4); h.hz=repelem(hz,4);
    h.friction_scale=repmat(1+.25*ood,n,1);
    h.entry_speed=repelem((.35+.65*rand(g,count,1)).*(2*(rand(g,count,1)>.5)-1),4);
    h.entry_hz=repelem(.55+.8*rand(g,count,1),4);
    command=zeros(801,n); delta=zeros(200,n,9);
    rows=cell(count,1);
    for j=1:count
        ix=4*j+(-3:0);
        stream=RandStream('mt19937ar','Seed',seeds(j));
        command(:,ix)=historyAndReference(stream,h(ix(1),:));
        [wave,rows{j}]=interventions(stream,split,domain,names(j));
        delta(:,ix,:)=repmat(reshape(wave,200,1,9),1,4,1);
    end
    probes=vertcat(rows{:});
    if period==17
        probes.shared_ms=min(200,period*ceil(probes.shared_ms/period));
        probes.unchanged_ms=min(200,probes.shared_ms+1);
    end
    h.command_sha256=ascope.wavehash(reshape(single(command),801,1,n));
    h.q0=command(1,:)';
    assert(isequal(command(601,:),command(1,:)));
    p=ascope.parameters(); p.sub=16; p.inner=struct('hz',h.hz);
    p.Fc=p.Fc*h.friction_scale(1); p.Fs=p.Fs*h.friction_scale(1); p.b=p.b*h.friction_scale(1);
    assert(p.delay==1 && p.Ts==.001);
    q=zeros(200,n,9,'single'); plan=q;
    past=zeros(200,8,n,'single'); stress=past;
    time=(0:599)'*.001;
    for k=1:9
        c=command;
        c(601:800,:)=c(601:800,:)+delta(:,:,k);
        if period==17
            index=601+period*floor((0:199)'/period);
            c(601:800,:)=double(single(c(index,:)));
        end
        plan(:,:,k)=single(c(601:800,:));
        y=ascope.current_loop(p,c,h.ratio,h.q0);
        assert(isequal(y.applied(601:800,:),c(600:799,:)));
        angle=y.q(602:801,:);
        q(:,:,k)=single(angle);
        if k==1
            reference=angle;
            early=cat(3,y.a(1:600,:),y.v(1:600,:),y.iSense(1:600,:),y.temp(1:600,:));
            at=sub2ind(size(c),601-h.duration-h.common,(1:n)');
            assert(all(y.w(at(~moving))==0) && all(abs(y.w(at(moving)))>.01));
            for j=1:n
                state=reshape(early(:,j,:),600,4);
                past(:,:,j)=sense(time,state,h.obs_seed(j),"nominal",c(1:600,j));
                stress(:,:,j)=sense(time,state,h.obs_seed(j),"stress",c(1:600,j));
            end
        else
            assert(isequal(early,cat(3,y.a(1:600,:),y.v(1:600,:),y.iSense(1:600,:),y.temp(1:600,:))));
            b=repelem(probes.shared_ms(k:9:end)',4);
            unchanged=(1:200)'<=b+1;
            initial=(1:200)'<=b;
            actual=plan(:,:,k); base=plan(:,:,1);
            first=sub2ind([200 n],b+1,1:n);
            assert(isequal(actual(initial),base(initial)) && all(actual(first)~=base(first)));
            assert(isequal(angle(unchanged),reference(unchanged)));
            assert(all(any(q(:,:,k)~=q(:,:,1),1)));
        end
    end
    signals=struct('past',past,'stress',stress,'plan',plan);
    fprintf('%s %s: %d parents passed source and prefix checks.\n',split,domain,count);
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

function [wave,rows]=interventions(s,split,domain,id)
    names=["original";"small+";"small-";"cross+";"cross-";"smooth+";"smooth-";"flat+";"flat-"];
    widths=[2*randi(s,[12 35]);2*randi(s,[35 55]);3*randi(s,[12 32]);4*randi(s,[10 22])];
    starts=zeros(4,1);
    for j=1:4
        starts(j)=randi(s,[1 199-widths(j)]);
    end
    starts(2)=randi(s,[max(1,110-widths(2)) min(90,199-widths(2))]);
    amp=[.005+.007*rand(s);.015+.020*rand(s);.010+.035*rand(s);.012+.028*rand(s)];
    wave=zeros(200,9);
    for j=1:4
        t=(0:widths(j))'/widths(j);
        switch j
            case 1
                v=1-abs(2*t-1);
            case 2
                v=16*t.^2.*(1-t).^2;
            case 3
                x=min(3*t,1.5*(1-t));
                v=x.^2.*(3-2*x);
            case 4
                v=min(1,4*min(t,1-t));
        end
        v([1 end])=0;
        assert(abs(max(v)-1)<1e-12 && all(v(2:end-1)>0));
        wave(1+starts(j)+(0:widths(j)),2*j+(0:1))=amp(j)*[v -v];
    end
    assert(starts(2)<=90 && starts(2)+widths(2)>=110 && all(wave(1,:)==0));
    b=[200;repelem(starts+1,2)];
    rows=table(repmat(split,9,1),repmat(id,9,1),repmat(domain,9,1),(1:9)',names, ...
        [0;repelem(starts,2)],[0;repelem(widths,2)],[0;repelem(amp,2).*repmat([1;-1],4,1)], ...
        b,min(200,b+1),'VariableNames',{'split','parent_id','domain','index','branch', ...
        'start_ms','duration_ms','amplitude_rad','shared_ms','unchanged_ms'});
end

function z=sense(t,x,seed,mode,u)
    a=ascope.observe(t,x,seed,mode);
    full=[u a.q a.w a.age a.repeat a.i a.temp a.stamp];
    z=single(full(401:600,:));
end
