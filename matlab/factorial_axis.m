% AS-010JD. Fully crossed virtual-plant interventions, with common histories.
% From repository root: run('matlab/factorial_axis.m')
factorialAxis(fileparts(fileparts(mfilename('fullpath'))));

function factorialAxis(root)
    started=tic;
    out=fullfile(root,'results');
    folder=fullfile(root,'local','factorial');
    if ~isfolder(folder), mkdir(folder); end
    % Use only the command design of the new draw, not its simulated labels.
    [src,b,x]=ascope.new_domain("factorial","id",48,8310000,1);
    cmd=zeros(801,192);
    for j=1:48
        four=4*j+(-3:0);
        row=src(four(1),:);
        cmd(:,four)=historyAndReference(RandStream('mt19937ar','Seed',row.seed),row);
    end
    assert(isequal(ascope.wavehash(reshape(single(cmd),801,1,[])),src.command_sha256));
    assert(isequal(single(cmd(401:600,:)),reshape(x.past(:,1,:),200,192)));
    assert(isequal(single(cmd(601:800,:)),x.plan(:,:,1)));
    sample=1+17*floor((0:199)'/17);
    b.domain=[];
    b.shared_ms=min(200,17*ceil(b.shared_ms/17));
    b.unchanged_ms=min(200,b.shared_ms+1);
    b.raw_plan_sha256=ascope.wavehash(reshape(permute(x.plan(:,1:4:end,:),[1 3 2]),200,1,[]));
    b.plan_sha256=ascope.wavehash(reshape(permute(x.plan(sample,1:4:end,:),[1 3 2]),200,1,[]));
    assert(numel(unique([b.raw_plan_sha256;b.plan_sha256]))==864);
    [ab,motion,freq,drag,loadIndex,parent]=ndgrid(1:2,0:1,1:3,0:1,0:1,1:48);
    source=4*(parent(:)-1)+2*motion(:)+ab(:);
    m=src(source,:); m.domain=[]; n=height(m);
    m.local_column=(1:n)';
    m.ratio=.75+.45*loadIndex(:); m.friction_scale=1+.25*drag(:);
    hz=[210;110;320]; m.hz=hz(freq(:));
    m.condition=1+motion(:)+2*(freq(:)-1)+6*drag(:)+12*loadIndex(:);
    m.pair_id=m.parent_id+compose("_C%02d",m.condition);
    m.trace_id=m.pair_id+"_"+m.member;
    assert(n==2304 && numel(unique(m.trace_id))==2304 && numel(unique(m.pair_id))==1152);
    assert(isequal(m.moving,logical(motion(:))) && isequal(m.condition,repmat(repelem((1:24)',2),48,1)));
    assert(isequal(m.pair_id(1:2:end),m.pair_id(2:2:end)));
    assert(isequal(m.parent_id(1:48:end),b.parent_id(1:9:end)));
    checkIsolation(m,b,out);
    plan=x.plan(:,source,:);
    q=zeros(200,n,9,'single'); state=zeros(n,5,'single');
    past=zeros(200,8,n,'single'); stress=past;
    time=(0:599)'*.001;
    for scale=[1 1.25]
        ix=find(m.friction_scale==scale); sizeBlock=numel(ix);
        p=ascope.parameters(); p.sub=16; p.inner=struct('hz',m.hz(ix));
        p.Fc=p.Fc*scale; p.Fs=p.Fs*scale; p.b=p.b*scale;
        assert(p.delay==1 && p.Ts==.001);
        c=cmd(:,source(ix));
        for k=1:9
            c(601:800,:)=double(plan(sample,ix,k));
            y=ascope.current_loop(p,c,m.ratio(ix),m.q0(ix));
            assert(isequal(y.applied(601:800,:),c(600:799,:)));
            q(:,ix,k)=single(y.q(602:801,:));
            cut=[y.q(601,:);y.w(601,:);y.iSense(601,:);y.integ(601,:);y.tau(601,:)]';
            if k==1
                original=y.q(602:801,:);
                reference=cut;
                state(ix,:)=single(cut);
                pre=cat(3,y.a(1:600,:),y.v(1:600,:),y.iSense(1:600,:),y.temp(1:600,:));
                onset=sub2ind(size(c),601-m.duration(ix)-m.common(ix),(1:sizeBlock)');
                assert(all(y.w(onset(~m.moving(ix)))==0) && all(abs(y.w(onset(m.moving(ix))))>.01));
                for j=1:sizeBlock
                    h=reshape(pre(:,j,:),600,4);
                    past(:,:,ix(j))=sense(time,h,m.obs_seed(ix(j)),"nominal",c(1:600,j));
                    stress(:,:,ix(j))=sense(time,h,m.obs_seed(ix(j)),"stress",c(1:600,j));
                end
            else
                assert(isequal(cut,reference));
                assert(isequal(pre,cat(3,y.a(1:600,:),y.v(1:600,:),y.iSense(1:600,:),y.temp(1:600,:))));
                shared=b.shared_ms(9*(parent(ix)-1)+k)';
                [~,first]=max(plan(sample,ix,k)~=plan(sample,ix,1),[],1);
                assert(isequal(first,shared+1));
                mask=(1:200)'<=shared+1;
                v=y.q(602:801,:);
                assert(isequal(v(mask),original(mask)));
                assert(all(any(q(:,ix,k)~=q(:,ix,1),1)));
            end
            fprintf('Friction %.2f branch %d OK, %.1f s\n',scale,k,toc(started));
            clear y
        end
    end
    assert(isequal(reshape(past(:,1,:),200,n),single(cmd(401:600,source))));
    for data={past,stress}
        z=data{1};
        stamp=double(squeeze(z(:,8,:))); age=double(squeeze(z(:,4,:)));
        assert(all(diff(stamp)>=0,'all') && all(age>=0,'all'));
        assert(max(abs(stamp+age-(400:599)'*.001),[],'all')<1e-6);
        assert(isequal(logical(squeeze(z(2:end,5,:))),diff(stamp)==0));
        assert(isequal(z(:,[1 4 5 8],:),z(:,[1 4 5 8],48*(parent(:)-1)+mod(source-1,4)+1)));
    end
    m.past_sha256=ascope.wavehash(past);
    m.stress_sha256=ascope.wavehash(stress);
    m.plan_sha256=ascope.wavehash(permute(plan,[1 3 2]));
    m.q_sha256=ascope.wavehash(permute(q,[1 3 2]));
    m.state_sha256=ascope.wavehash(reshape(state',5,1,[]));
    assert(numel(unique(m.plan_sha256))==48);
    inputs=fullfile(folder,'inputs.mat'); labels=fullfile(folder,'labels.mat');
    if ~isfile(inputs) && ~isfile(labels)
        save(inputs,'past','stress','plan','-v7');
        save(labels,'q','state','-v7');
    end
    u=load(inputs); v=load(labels);
    assert(numel(fieldnames(u))==3 && numel(fieldnames(v))==2);
    assert(isequal(u.past,past) && isequal(u.stress,stress) && isequal(u.plan,plan));
    assert(isequal(v.q,q) && isequal(v.state,state));
    writetable(m,fullfile(out,'factorial_manifest.csv'));
    writetable(b,fullfile(out,'factorial_branches.csv'));
    fprintf('AS-010JD data PASS. 48 parents, 2304 histories, 20736 responses in %.1f s.\n',toc(started));
    summarizeEffects(m,b,double(q),double(state),out);
end

function checkIsolation(m,b,out)
    assert(numel(unique([m.seed;m.obs_seed]))==96);
    for filename=["continuous_manifest","new_conditions_manifest","transfer_manifest"]
        old=readtable(fullfile(out,filename+".csv"),'TextType','string');
        assert(isempty(intersect([m.seed;m.obs_seed],[old.seed;old.obs_seed])));
        assert(isempty(intersect(m.parent_id,old.parent_id)));
        assert(isempty(intersect(m.command_sha256,old.command_sha256)));
        if filename=="continuous_manifest"
            assert(isempty(intersect([b.raw_plan_sha256;b.plan_sha256],old.plan_sha256)));
        end
    end
    for filename=["new_conditions_branches","new_held_source","transfer_branches"]
        old=readtable(fullfile(out,filename+".csv"),'TextType','string');
        assert(isempty(intersect([b.raw_plan_sha256;b.plan_sha256],old.plan_sha256)));
        if filename=="transfer_branches"
            assert(isempty(intersect([b.raw_plan_sha256;b.plan_sha256],old.raw_plan_sha256)));
        end
    end
end

function z=sense(t,x,seed,mode,u)
    a=ascope.observe(t,x,seed,mode);
    full=[u a.q a.w a.age a.repeat a.i a.temp a.stamp];
    z=single(full(401:600,:));
end

% Local replay of AS-010D's private function. The 801-point command hashes
% are checked against the original generator before applying interventions.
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

function summarizeEffects(m,b,q,state,out)
    names=["inertia","friction","slow_PI","fast_PI","moving"];
    cols=[1 2 3 3 4];
    levels=[1 1 1 2 1];
    f=[double(m.ratio>1) double(m.friction_scale>1) double(m.hz==110)+2*double(m.hz==320) double(m.moving)];
    detail=cell(10,1); summary=cell(10,1); row=0;
    for factor=1:5
        key=cols(factor); other=setdiff(1:4,key);
        for scope=["base","marginal"]
            keep=true(height(m),1);
            if scope=="base", keep=all(f(:,other)==0,2); end
            a=find(keep & f(:,key)==0); c=find(keep & f(:,key)==levels(factor));
            assert(isequal(f(a,other),f(c,other)) && isequal(m.parent_id(a),m.parent_id(c)) && ...
                isequal(m.member(a),m.member(c)));
            gap=q(:,c,:)-q(:,a,:);
            rmsq=reshape(sqrt(mean(gap.^2,1)),numel(a),9);
            response=zeros(numel(a),8);
            for j=2:9
                unchanged=repelem(b.unchanged_ms(j:9:end),numel(a)/48);
                active=(1:200)'>unchanged';
                response(:,j-1)=sqrt(sum(((gap(:,:,j)-gap(:,:,1)).*active).^2,1)./sum(active,1))';
            end
            stats=[rmsq(:,1) mean(rmsq,2) mean(response,2) abs(state(c,:)-state(a,:))];
            fields={'original_rad','all_rad','effect_rad','cut_q_rad','cut_w_rad_s', ...
                'cut_iSense_A','cut_integ_Nm','cut_tau_Nm'};
            parent=zeros(48,numel(fields));
            for j=1:numel(fields)
                parent(:,j)=mean(reshape(stats(:,j),[],48),1)';
            end
            row=row+1;
            detail{row}=[table(repmat(names(factor),48,1),repmat(scope,48,1),m.parent_id(1:48:end), ...
                'VariableNames',{'factor','scope','parent_id'}),array2table(parent,'VariableNames',fields)];
            ordered=sort(parent,1);
            summary{row}=[table(names(factor),scope,48,numel(a)/96,numel(a), ...
                'VariableNames',{'factor','scope','parents','contrasts_per_parent','paired_traces'}), ...
                array2table(mean(parent,1),'VariableNames',fields), ...
                array2table(ordered(ceil(.95*48),1:3),'VariableNames',{'p95_original_rad','p95_all_rad','p95_effect_rad'})];
        end
    end
    writetable(vertcat(detail{:}),fullfile(out,'factorial_effect_parents.csv'));
    writetable(vertcat(summary{:}),fullfile(out,'factorial_effects.csv'));
end
