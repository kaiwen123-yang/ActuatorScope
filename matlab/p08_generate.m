function [m,probe]=p08_generate(root,firmware,seed,split,idPrefix,prefix,filename)
% Shared simulation source for P08S, P08X, P08H and P08N. Keep this file outside
% +ascope: the original P07 preflight hashes every .m file inside it.
    started=tic;
    out=fullfile(root,'results');
    dest=fullfile(root,'local','p08');
    if ~isfolder(dest), mkdir(dest); end
    [meta,u,r,menu]=design(seed,split,idPrefix);
    checkPrior(meta,out);
    n=height(meta);
    branches=size(menu,2);
    total=numel(firmware)*n;
    ref=repmat(r,1,numel(firmware));
    plans=repmat(menu,1,1,numel(firmware));
    past=zeros(200,8,total,'single');
    future=past;
    q=zeros(200,branches,total,'single');
    probe=zeros(205,6,4,total*(branches==7),'single');
    rows=cell(numel(firmware),1);
    for j=1:numel(firmware)
        p=ascope.parameters();
        p.sub=16;
        p.inner=struct('hz',repmat(meta.hz',1,branches));
        switch firmware(j)
            case "delay3"
                p.delay=3;
            case "kp80"
                p.kp=.8*p.kp;
            case "kp120"
                p.kp=1.2*p.kp;
            case "limit80"
                p.uMax=.8*p.uMax;
            case "conditional"
                p.controller="conditional";
            case "combo"
                p.delay=2;
                p.kp=25.2;
                p.uMax=2.55;
                p.controller="conditional";
            case "x_low"
                p.delay=3;
                p.kp=22.8;
                p.uMax=2.35;
                p.controller="conditional";
            case "x_high"
                p.delay=2;
                p.kp=33;
                p.uMax=2.48;
            case "x_out"
                p.delay=3;
                p.kp=30;
                p.uMax=2.62;
                p.aw=6;
                p.friction="stribeck";
            otherwise
                assert(firmware(j)=="base");
        end
        if split=="repeat"
            % Keep the historical names for column alignment only.
            assert(isequal(firmware,["base","limit80"]));
            limits=[2.78 2.31];
            p.uMax=limits(j);
        end
        ix=(j-1)*n+(1:n);
        block=meta;
        block.local_column=ix';
        block.firmware=repmat(firmware(j),n,1);
        block.pair_id=block.parent_id+"_"+block.firmware;
        block.trace_id=block.pair_id+"_"+block.member;
        block.delay_ms=repmat(p.delay,n,1);
        block.kp=repmat(p.kp,n,1);
        block.limit_Nm=repmat(p.uMax,n,1);
        block.integrator=repmat(p.controller,n,1);
        if split=="combinations"
            block.aw=repmat(p.aw,n,1);
            block.friction=repmat(p.friction,n,1);
        end
        [past(:,:,ix),q(:,:,ix),future(:,:,ix),readback]=simulate(p,block,u,menu);
        if branches==7
            probe(:,:,:,ix)=readback;
        end
        rows{j}=block;
        fprintf('%s: %d histories x %d branches, %.1f s elapsed.\n',firmware(j),n,branches,toc(started));
    end
    m=vertcat(rows{:});
    assert(n==128 && numel(unique(m.trace_id))==total && numel(unique(m.pair_id))==total/2);
    assert(all(isfinite(q),'all') && all(isfinite(past),'all'));
    first=1+mod(0:total-1,n);
    assert(isequal(ref,ref(:,first)) && isequal(plans,plans(:,:,first)));
    assert(isequal(past(:,[1 4 5 8],:),past(:,[1 4 5 8],first)));
    assert(isequal(future(:,[1 4 5 8],:),future(:,[1 4 5 8],first)));
    m.past_sha256=ascope.wavehash(past);
    m.q_sha256=ascope.wavehash(q);
    if branches==5
        m.future_sha256=ascope.wavehash(future);
    end
    assert(isequal(m.reference_sha256,ascope.wavehash(reshape(ref,200,1,[]))));
    assert(isequal(m.plans_sha256,ascope.wavehash(plans)));
    inputs=fullfile(dest,prefix+"inputs.mat");
    labels=fullfile(dest,prefix+"labels.mat");
    if ~isfile(inputs) && ~isfile(labels)
        save(inputs,'past','ref','plans','-v7');
        save(labels,'q','-v7');
    end
    a=load(inputs); b=load(labels);
    assert(numel(fieldnames(a))==3 && isscalar(fieldnames(b)));
    assert(isequal(a.past,past) && isequal(a.ref,ref) && isequal(a.plans,plans) && isequal(b.q,q));
    % The extra telemetry is unavailable to the initial 600 ms forecast.
    % Even the later forecast may use only its already received prefix.
    if branches==5
        received=fullfile(dest,prefix+"received.mat");
        if ~isfile(received), save(received,'future','-v7'); end
        c=load(received);
        assert(isscalar(fieldnames(c)) && isequal(c.future,future));
    end
    file=fullfile(out,filename);
    if ~isfile(file), writetable(m,file); end
    loaded=readtable(file,'TextType','string','VariableNamingRule','preserve');
    assert(isequal(loaded.Properties.VariableNames,m.Properties.VariableNames));
    for name=string(loaded.Properties.VariableNames)
        if isstring(m.(name))
            assert(isequal(m.(name),loaded.(name)));
        else
            assert(all(abs(double(m.(name))-double(loaded.(name)))<1e-10));
        end
    end
    fprintf('P08 source PASS: 64 %s parents, %d histories, %d branches in %.1f s.\n', ...
        split,total,branches*total,toc(started));
end

function [m,u,r,menu]=design(seed,split,idPrefix)
    s=RandStream('mt19937ar','Seed',seed);
    [direction,strong,moving,wave,duration]=ndgrid([-1 1],0:1,0:1,1:2,[12 18 24 32]);
    cells=[direction(:),strong(:),moving(:),wave(:),duration(:)];
    cells=cells(randperm(s,64),:);
    offset=10000*(split=="challenge")+20000*(split=="combinations")+30000*(split=="repeat");
    seeds=seed+offset+randperm(s,4000,64)';
    ratio=.55+.68*rand(s,64,1);
    hz=110+210*rand(s,64,1);
    common=randi(s,[10 14],64,1);
    amp=.02+.02*rand(s,64,1);
    id=repelem((1:64)',2);
    u=zeros(600,128,'single');
    r=zeros(200,128,'single');
    grid=(0:199)';
    bins=floor(grid/17);
    pulse=zeros(12,1);
    pulse(1:3)=[.5 1 .5];
    late=circshift(pulse,6);
    offsets=[zeros(12,1),pulse,-pulse,late,-late];
    if any(split==["hidden","repeat"])
        offsets=pulse*[0 1 -1 3 -3 5 -5];
    end
    menu=zeros(200,size(offsets,2),128,'single');
    for j=1:64
        ix=2*j+[-1 0];
        g=RandStream('mt19937ar','Seed',seeds(j));
        [command,ref]=waveforms(g,cells(j,:),common(j));
        u(:,ix)=single(command);
        r(:,ix)=repmat(single(ref),1,2);
        held=ref(1+17*bins) + amp(j)*offsets(1+bins,:);
        menu(:,:,ix)=repmat(single(held),1,1,2);
    end
    assert(isequal(menu,menu(1+17*bins,:,:)));
    assert(isequal(reshape(menu(:,1,:),200,[]),r(1+17*bins,:)));
    assert(isequal(menu(:,:,1:2:end),menu(:,:,2:2:end)));
    assert(isequal(u(end-9:end,1:2:end),u(end-9:end,2:2:end)));
    m=table(repmat(split,128,1),compose(idPrefix+"%03d",id),repmat(["A";"B"],64,1), ...
        seeds(id),seeds(id)+500000,cells(id,1),cells(id,2),cells(id,3),cells(id,4),cells(id,5), ...
        common(id),amp(id),ratio(id),hz(id),ones(128,1), ...
        'VariableNames',{'split','parent_id','member','seed','obs_seed','reversal_sign','strong', ...
        'moving','waveform','duration_ms','common_ms','pulse_rad','ratio','hz','friction_scale'});
    m.command_sha256=ascope.wavehash(reshape(u,600,1,[]));
    m.reference_sha256=ascope.wavehash(reshape(r,200,1,[]));
    m.plans_sha256=ascope.wavehash(menu);
    assert(numel(unique(m.command_sha256))==128 && numel(unique(m.reference_sha256))==64);
    assert(numel(unique(m.plans_sha256))==64 && numel(unique([m.seed;m.obs_seed]))==128);
end

function [u,ref]=waveforms(s,layout,tail)
    sg=layout(1); duration=layout(5);
    onset=601-tail-duration;
    assert(onset-1>=552);
    q0=.06*(rand(s)-.5);
    u=q0*ones(600,2);
    if layout(3)
        dt=((1:onset-1)'-onset)*.001;
        v=(2*(rand(s)>.5)-1)*(.35+.55*rand(s));
        w=2*pi*(.6+.8*rand(s));
        ramp=.5-.5*cos(pi*min(1,(0:onset-2)'/120));
        u(1:onset-1,:)=q0+repmat(v/w*sin(w*dt).*ramp,1,2);
    end
    if layout(2)
        peak=.31+.15*rand(s); hold=.37+.15*rand(s);
    else
        peak=.06+.023*rand(s); hold=.048+.017*rand(s);
    end
    t=(1:duration)'/(duration+1);
    pivot=.18+.18*rand(s);
    z=min(t/pivot,(1-t)/(1-pivot));
    pulse=.2+.8*z.^2.*(3-2*z);
    u(onset:onset+duration-1,:)=q0-sg*peak*[pulse,flipud(pulse)];
    u(onset+duration:600,:)=q0-sg*hold;
    t=(0:199)'*.001;
    if layout(4)==1
        w=2*pi*(.55+.85*rand(s));
        ref=q0+sg*(.22+.32*rand(s))/w*sin(w*t);
    else
        turn=.07+.04*rand(s);
        z=min(t/turn,(.2-t)/(.2-turn));
        ref=q0+sg*(.015+.025*rand(s))*z.^2.*(3-2*z);
    end
end

function [past,q,future,probe]=simulate(p,m,u,menu)
    n=height(m);
    branches=size(menu,2);
    assert(p.Ts==.001 && ismember(p.delay,[1 2 3]) && all(m.friction_scale==1));
    % Replay each history identically for every branch and check the full cut.
    cmd=[repmat(u,1,branches);reshape(permute(menu,[1 3 2]),200,[])];
    cmd=double([cmd;cmd(end,:)]);
    y=ascope.current_loop(p,cmd,repmat(m.ratio',1,branches),cmd(1,:));
    assert(isequal(y.applied(601:800,:),cmd((601:800)-p.delay,:)));
    for field=["q","w","a","v","i","iSense","iInt","integ","temp","bristle"]
        h=y.(field)(1:601,:);
        assert(isequal(h,repmat(h(:,1:n),1,branches)));
    end
    q=single(permute(reshape(y.q(602:801,:),200,n,branches),[1 3 2]));
    starts=[0 0 102 102];
    if branches==7
        starts=zeros(1,6);
    end
    for j=2:branches
        first=starts(j-1)+1;
        assert(all(menu(first,j,:)~=menu(first,1,:),'all'));
        assert(isequal(menu(1:first-1,j,:),menu(1:first-1,1,:)));
        last=starts(j-1)+p.delay;
        assert(isequal(q(1:last,j,:),q(1:last,1,:)));
    end
    % At the next cut (685 ms), late branches are still identical to
    % the executed original. Check the raw observables as well as commands.
    if branches==5
        for field=["a","v","iSense","temp"]
            state=y.(field)(1:685,:);
            assert(isequal(state(:,1:n),state(:,3*n+1:4*n),state(:,4*n+1:5*n)));
        end
        assert(isequal(menu(1:85,1,:),menu(1:85,4,:),menu(1:85,5,:)));
    end
    t=(0:799)'*.001;
    past=zeros(200,8,n,'single');
    future=past;
    for i=1:n
        % Columns 1:n belong only to the original plan, never a pulse branch.
        x=[y.a(1:800,i),y.v(1:800,i),y.iSense(1:800,i),y.temp(1:800,i)];
        initial=receivedData(t(1:600),x(1:600,:),m.obs_seed(i),cmd(1:600,i));
        data=receivedData(t,x,m.obs_seed(i),cmd(1:800,i));
        assert(isequal(data(1:600,:),initial));
        past(:,:,i)=initial(401:600,:);
        future(:,:,i)=data(601:800,:);
    end
    assert(isequal(reshape(past(:,1,:),200,[]),u(401:600,:)));
    assert(isequal(future(:,1,:),menu(:,1,:)));
    assert(isequal(past(:,[4 5 8],1:2:end),past(:,[4 5 8],2:2:end)));
    probe=[];
    if branches==7
        % A separate calibration trial starts at the same deterministic reset.
        % Only the observation stream changes. Never expose a true load state.
        branches=[1 2 4 6];
        probe=zeros(205,6,4,n,'single');
        for b=1:4
            for i=1:n
                k=i+n*(branches(b)-1);
                x=[y.a(1:685,k),y.v(1:685,k),y.iSense(1:685,k),y.temp(1:685,k)];
                z=receivedData(t(1:685),x,m.obs_seed(i)+2000000,cmd(1:685,k));
                probe(:,:,b,i)=z(481:685,1:6);
            end
        end
        assert(isequal(probe(1:120,:,:,:),repmat(probe(1:120,:,1,:),1,1,4,1)));
        assert(isequal(reshape(probe(121:end,1,:,:),85,4,n),menu(1:85,branches,:)));
        assert(isequal(probe(:,4:5,:,:),repmat(probe(:,4:5,1,:),1,1,4,1)));
    end
end

function data=receivedData(t,x,seed,cmd)
    a=ascope.observe(t,x,seed,"nominal");
    data=single([cmd,a.q,a.w,a.age,a.repeat,a.i,a.temp,a.stamp]);
end

function checkPrior(m,out)
    if m.split(1)=="combinations"
        for old=["p08_source","p08_challenge"]
            prior=readtable(fullfile(out,old+".csv"),'TextType','string');
            assert(isempty(intersect([m.seed;m.obs_seed],[prior.seed;prior.obs_seed])));
            for key=["parent_id","command_sha256","reference_sha256","plans_sha256"]
                assert(isempty(intersect(m.(key),prior.(key))));
            end
        end
    end
    for name=["continuous_manifest","new_conditions_manifest","transfer_manifest", ...
              "factorial_manifest","mismatch_manifest","orth_manifest","p07_manifest"]
        prior=readtable(fullfile(out,name+".csv"),'TextType','string');
        assert(isempty(intersect([m.seed;m.obs_seed],[prior.seed;prior.obs_seed])));
        assert(isempty(intersect(m.parent_id,prior.parent_id)));
        assert(isempty(intersect(m.command_sha256,prior.command_sha256)));
        if ismember('reference_sha256',prior.Properties.VariableNames)
            assert(isempty(intersect(m.reference_sha256,prior.reference_sha256)));
        end
    end
end
