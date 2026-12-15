% AS-010JI. Isolated synthetic cut-state interventions. No hardware, weights or held-out files.
stateInterventions(fileparts(fileparts(mfilename('fullpath'))));

function stateInterventions(root)
    p=ascope.parameters();
    [command,m]=designInputs(p.Ts);
    p.sub=16;
    p.inner=struct('hz',m.hz);
    n=height(m);
    assert(n==48 && height(unique(m(:,2:6)))==48);
    cut=601;
    original=ascope.current_loop(p,command,m.ratio,m.q0);
    % One delayed outer request remains in the queue when we branch.
    applied=[m.q0';command(1:end-1,:)];
    assert(isequal(applied,original.applied));
    x0=zeros(11,n);
    x0([2 4],:)=[m.q0';m.q0'];
    [whole,initial]=advance(p,applied,m.ratio',m.hz',x0,zeros(1,n),cut);
    checkMatch(whole,original,1:801);
    % initial = i, a, v, q, w, bristle, temperature rise, iSense, outer, inner, clip count.
    fields={'i_A','a_rad','v_rad_s','q_rad','w_rad_s','bristle_rad', ...
        'rise_K','sensor_A','outer_Nm','inner_V','preceding_clips'};
    m=[m array2table(initial','VariableNames',fields)];
    m.twist_rad=m.a_rad-m.q_rad;
    m.queued_error_rad=applied(cut,:)'-m.a_rad;
    m.outer_clipped=abs(original.raw(cut,:))'>p.uMax;
    m.command_hash=ascope.wavehash(reshape(single(command),801,1,n));

    % Coordinates are independent except the two explicitly coupled controls.
    cases=["intact","feedback_plus","feedback_minus","angle_plus","load_speed_zero", ...
        "rotor_speed_zero","both_speeds_zero","current_zero","sensor_zero", ...
        "sensor_synced","current_sensor_zero","outer_zero","inner_zero", ...
        "bristle_zero","twist_zero","rise_zero"];
    nc=numel(cases);
    state=repmat(initial,1,nc);
    bias=zeros(1,n*nc);
    subset=@(j)(j-1)*n+(1:n);
    for j=1:nc
        ix=subset(j);
        switch cases(j)
            case "intact"
                assert(isequal(state(:,ix),initial));
            case "feedback_plus"
                bias(ix)=1e-3;
            case "feedback_minus"
                bias(ix)=-1e-3;
            case "angle_plus"
                state([2 4],ix)=state([2 4],ix)+1e-3; % rigid translation preserves twist
            case "load_speed_zero"
                state(5,ix)=0;
            case "rotor_speed_zero"
                state(3,ix)=0;
            case "both_speeds_zero"
                state([3 5],ix)=0;
            case "current_zero"
                state(1,ix)=0;
            case "sensor_zero"
                state(8,ix)=0;
            case "sensor_synced"
                state(8,ix)=initial(1,:);
            case "current_sensor_zero"
                state([1 8],ix)=0;
            case "outer_zero"
                state(9,ix)=0;
            case "inner_zero"
                state(10,ix)=0;
            case "bristle_zero"
                state(6,ix)=0;
            case "twist_zero"
                state(4,ix)=initial(2,:); % preserve rotor angle and current position error
            case "rise_zero"
                state(7,ix)=0;
            otherwise
                error('Unknown intervention')
        end
    end
    req=repmat(applied(cut:end,:),1,nc);
    after=advance(p,req,repmat(m.ratio',1,nc),repmat(m.hz',1,nc),state,bias,0);
    checkMatch(after(:,1:n,:),original,cut:801);
    assert(isequal(after(:,:,9),req));
    % Perturbing the observed error at the cut must not modify the physical cut state.
    for j=2:3
        assert(isequal(after(1,subset(j),1:8),after(1,1:n,1:8)));
    end
    report=cell(nc,1);
    summary=cell(nc*3,1);
    count=0;
    for j=1:nc
        ix=subset(j);
        q=after(2:end,ix,4)-after(2:end,1:n,4);
        tau=after(2:end,ix,12)-after(2:end,1:n,12);
        row=table(repmat(cases(j),n,1),m.parent,m.moving,m.strong, ...
            after(1,ix,11)'-after(1,1:n,11)', ...
            'VariableNames',{'intervention','parent','moving','strong','cut_u_change_Nm'});
        for window=[20 50 200]
            dq=sqrt(mean(q(1:window,:).^2,1))'*1000;
            dt=sqrt(mean(tau(1:window,:).^2,1))'*1000;
            row.("dq"+window+"_mrad")=dq;
            row.("dtau"+window+"_mNm")=dt;
            count=count+1;
            sq=sort(dq); st=sort(dt);
            [~,worst]=max(dq);
            summary{count}=table(cases(j),window,n,mean(dq),median(dq), ...
                sq(ceil(.95*n)),max(dq),m.parent(worst),nnz(dq==0), ...
                mean(dt),median(dt),st(ceil(.95*n)),max(dt), ...
                mean(dq(m.moving)),mean(dq(~m.moving)),mean(dq(m.strong)),mean(dq(~m.strong)), ...
                'VariableNames',{'intervention','ms','parents','mean_mrad','median_mrad', ...
                'p95_mrad','max_mrad','max_parent','zero_pairs','mean_mNm','median_mNm', ...
                'p95_mNm','max_mNm','moving_mrad','rest_mrad','strong_mrad','weak_mrad'});
        end
        report{j}=row;
    end
    detail=vertcat(report{:});
    s=vertcat(summary{:});
    assert(height(detail)==n*nc && height(s)==3*nc);
    assert(all(s.max_mrad(1:3)==0 & s.max_mNm(1:3)==0));
    assert(all(s.max_mrad(4:end)>0));
    fprintf('Exact checks: 801 x 48 x 19 and 201 x 48 x 19. Clipped at cut: %d/%d.\n', ...
        nnz(m.outer_clipped),n)
    disp(s(s.ms==200,[1 4 5 6 8 9 10]));
    out=fullfile(root,'results');
    writetable(m,fullfile(out,'state_intervention_inputs.csv'));
    writetable(detail,fullfile(out,'state_intervention_pairs.csv'));
    writetable(s,fullfile(out,'state_intervention_summary.csv'));
end

function [cmd,meta]=designInputs(Ts)
    % New deterministic development commands, no v1/test or v3 data read.
    [mv,high,sg,pre,holdTicks]=ndgrid([false true],[false true],[-1 1],[8 16 24],[6 14]);
    moving=mv(:); strong=high(:); direction=sg(:); duration=pre(:); common=holdTicks(:);
    n=numel(moving);
    parent=compose("JI%02d",(1:n)');
    seed=831600+(1:n)';
    params=zeros(n,7); cmd=zeros(801,n);
    for j=1:n
        rnd=RandStream('mt19937ar','Seed',seed(j));
        z=rand(rnd,1,7);
        params(j,:)=[.52+.46*z(1),140+140*z(2),.06*z(3)-.03, ...
            .38+.56*z(4),.55+.75*z(5),.97+.06*z(6),.35+.5*z(7)];
        q0=params(j,3);
        s=direction(j);
        cmd(:,j)=q0;
        first=601-common(j)-duration(j);
        if moving(j)
            t=((1:first-1)'-first)*Ts;
            ramp=min(1,((1:first-1)'-1)/120);
            w=2*pi*params(j,5);
            cmd(1:first-1,j)=q0+s*params(j,4)/w*sin(w*t).*(.5-.5*cos(pi*ramp));
        end
        levels=[.055 .05];
        if strong(j)
            levels=[.47 .60];
        end
        cmd(first:600-common(j),j)=q0-s*params(j,6)*levels(1);
        cmd(601-common(j):600,j)=q0-s*params(j,6)*levels(2);
        w=2*pi*params(j,7);
        cmd(601:end,j)=q0+s*.32/w*sin((0:200)'*w*Ts);
    end
    meta=[table(parent,moving,strong,direction,duration,common,seed), ...
        array2table(params,'VariableNames',{'ratio','hz','q0','motion_scale','motion_hz', ...
        'preload_scale','future_hz'})];
    assert(numel(unique(meta.seed))==48 && all(cmd(601,:)==meta.q0'));
end

function checkMatch(arr,ref,rows)
    names=["i","a","v","q","w","bristle","temp","integ","applied","raw","u","tau", ...
        "fric","voltage","demand","iSense","iInt","vRaw","vSatCount"];
    assert(isequal(size(arr),[numel(rows) 48 numel(names)]));
    for j=1:numel(names)
        assert(isequal(arr(:,:,j),ref.(names(j))(rows,:)),'Cross-check failed for %s',names(j))
    end
end

function [log,atCut]=advance(p,requests,ratio,hz,initial,errorBias,cut)
    % Restricted independent restart implementation of the repository current_loop model.
    % No sensor quantization, inner delay or extra bias. Preserve the pre-update clock.
    assert(p.sub==16 && p.delay==1 && p.elastic && p.controller=="backcalc");
    assert(p.friction=="bristle" && p.thermal && p.gap>0 && p.Ts==.001);
    [nt,n]=size(requests);
    period=p.Ts/4; h=p.Ts/p.sub;
    kp=2*pi*hz*p.L;
    ki=2*pi*hz*p.R;
    J=p.Jref*ratio;
    x=initial(1:8,:);
    outer=initial(9,:); inner=initial(10,:); clips=initial(11,:);
    log=zeros(nt,n,19);
    atCut=[];
    for k=1:nt
        if k==cut
            atCut=[x;outer;inner;clips];
        end
        request=requests(k,:);
        e=request-x(2,:);
        if k==1
            e=e+errorBias;
        end
        raw=p.kp*e-p.kd*x(3,:)+outer;
        u=min(p.uMax,max(-p.uMax,raw));
        demand=u/p.K;
        for m=1:4
            sense=x(8,:);
            err=demand-sense;
            openV=kp.*err+inner;
            V=max(-p.vMax,min(p.vMax,openV));
            if m==1
                [~,tau,fric]=flow(x,V,J,p);
                log(k,:,:)=reshape([x(1:7,:);outer;request;raw;u;tau;fric;V; ...
                    demand;sense;inner;openV;clips]',1,n,[]);
                clips=zeros(1,n);
                if k==nt
                    break
                end
            end
            clips=clips+(abs(openV)>p.vMax);
            inner=inner+period*(ki.*err+900*(V-openV));
            for r=1:4
                a=flow(x,V,J,p);
                b=flow(x+h/2*a,V,J,p);
                c=flow(x+h/2*b,V,J,p);
                d=flow(x+h*c,V,J,p);
                x=x+h/6*(a+2*b+2*c+d);
            end
        end
        outer=outer+p.Ts*(p.ki*e+p.aw*(u-raw));
    end
    log(:,:,7)=log(:,:,7)+p.ambient;
    assert(all(isfinite(log),'all'));
end

function [dx,tau,fric]=flow(x,V,J,p)
    i=x(1,:); v=x(3,:); z=x(6,:);
    R=p.R*(1+p.alpha*x(7,:));
    di=(V-R.*i-p.K*v)/p.L;
    limit=p.Fc+(p.Fs-p.Fc)*exp(-(v/p.vs).^2);
    dz=v-abs(v).*p.sigma.*z./limit;
    fric=p.b*v+p.sigma*z;
    twist=x(2,:)-x(4,:);
    gate=tanh(twist/p.gap);
    tau=p.spring*(twist-p.gap*gate)+p.damper*gate.^2.*(v-x(5,:));
    dv=(p.K*i-fric-tau)/p.Ja;
    dw=tau./J;
    dx=[di;v;dv;x(5,:);dw;dz;(R.*i.^2-p.cool*x(7,:))/p.heat;(i-x(8,:))/80e-6];
end
