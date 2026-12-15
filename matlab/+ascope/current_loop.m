function y=current_loop(p,command,ratio,q0)
%CURRENT_LOOP Virtual sampled current PI variant. No hardware interface.
% Same outer command and first 15 fields as ascope.rollout. An optional
% p.inner overrides the virtual defaults below. See current_loop.md.
    s=struct('updates',4,'hz',200,'aw',900,'sensorTau',80e-6, ...
        'bias',0,'quantum',0,'delay',0,'kRatio',1);
    if isfield(p,'inner')
        fields=fieldnames(p.inner);
        for j=1:numel(fields)
            assert(isfield(s,fields{j}),'Unknown inner-loop setting.');
            value=p.inner.(fields{j});
            if strcmp(fields{j},'hz')
                validateattributes(value,{'numeric'},{'real','vector','finite','positive'});
                assert(isscalar(value) || numel(value)==size(command,2), ...
                    'Supply one design frequency or one per trace.');
                value=reshape(value,1,[]);
            else
                validateattributes(value,{'numeric'},{'real','scalar','finite'});
            end
            s.(fields{j})=value;
        end
    end
    [nt,n]=size(command);
    q0=reshape(q0,1,[]);
    loadJ=p.Jref*reshape(ratio,1,[]);
    assert(nt>0 && n>0 && all(isfinite(command),'all') && all(isfinite(q0)));
    assert(numel(q0)==n && numel(loadJ)==n && all(isfinite(loadJ) & loadJ>0));
    assert(p.delay==fix(p.delay) && p.delay>=0 && p.delay<nt);
    assert(any(p.controller==["none","integrate","backcalc","conditional"]));
    assert(any(p.friction==["off","viscous","coulomb","stribeck","bristle"]));
    assert(p.K>0 && p.R>0 && p.L>0 && p.Ja>0 && p.gap>=0 && p.vMax>0);
    assert(s.updates>=1 && fix(s.updates)==s.updates && p.Ts>0);
    assert(p.sub>0 && mod(p.sub,s.updates)==0,'Keep clocks commensurate.');
    assert(all(s.hz>0) && s.aw>=0 && s.sensorTau>0 && s.quantum>=0 && ...
        any(s.delay==[0 1]) && s.kRatio>0);
    h=p.Ts/p.sub;
    assert(h<=2*s.sensorTau,'Reduce the integration step for this sensor pole.');
    period=p.Ts/s.updates;
    % Gain-design frequency is not a measured closed-loop bandwidth.
    kp=2*pi*s.hz*p.L;
    ki=2*pi*s.hz*p.R;
    physicalK=p.K*s.kRatio;
    % Continuous states: i,a,v,q,w,z,thermal rise,current sensor.
    x=zeros(8,n);
    x([2 4],:)=[q0;q0];
    outer=zeros(1,n);
    inner=outer; previous=outer; clipped=outer;
    columns=["i","a","v","q","w","bristle","temp","integ","applied", ...
        "raw","u","tau","fric","voltage","demand","iSense","iInt","vRaw","vSatCount"];
    logs=zeros(nt,n,numel(columns));
    for k=1:nt
        request=q0;
        if k>p.delay
            request=command(k-p.delay,:);
        end
        e=request-x(2,:);
        raw=p.kp*e-p.kd*x(3,:)+outer;
        u=min(p.uMax,max(-p.uMax,raw));
        demand=u/p.K;
        for m=1:s.updates
            sample=x(8,:)+s.bias;
            if s.quantum>0
                sample=s.quantum*round(sample/s.quantum);
            end
            measured=sample;
            if s.delay==1
                measured=previous;
            end
            previous=sample;
            err=demand-measured;
            unsat=kp.*err+inner;
            V=max(-p.vMax,min(p.vMax,unsat));
            if m==1
                [~,tau,fric]=derivative(x,V,physicalK,loadJ,p,s.sensorTau);
                % Counts belong to the completed interval ending at this stamp.
                logs(k,:,:)=reshape([x(1:7,:);outer;request;raw;u;tau;fric;V; ...
                    demand;measured;inner;unsat;clipped]',1,n,[]);
                clipped=zeros(1,n);
                if k==nt
                    break
                end
            end
            clipped=clipped+(abs(unsat)>p.vMax);
            inner=inner+period*(ki.*err+s.aw*(V-unsat));
            % Hold the clipped voltage across every RK stage until next sample.
            for r=1:p.sub/s.updates
                a=derivative(x,V,physicalK,loadJ,p,s.sensorTau);
                b=derivative(x+h/2*a,V,physicalK,loadJ,p,s.sensorTau);
                c=derivative(x+h/2*b,V,physicalK,loadJ,p,s.sensorTau);
                d=derivative(x+h*c,V,physicalK,loadJ,p,s.sensorTau);
                x=x+h/6*(a+2*b+2*c+d);
            end
        end
        switch p.controller
            case "none"
                outer(:)=0;
            case "integrate"
                outer=outer+p.Ts*p.ki*e;
            case "conditional"
                outer=outer+p.Ts*p.ki*e.*((raw-u).*e<=0);
            case "backcalc"
                outer=outer+p.Ts*(p.ki*e+p.aw*(u-raw));
        end
    end
    assert(all(isfinite(logs),'all'),'Non-finite dynamic state.');
    for j=1:numel(columns)
        y.(columns(j))=logs(:,:,j);
    end
    y.temp=y.temp+p.ambient;
end

function [dx,tau,fric]=derivative(x,V,K,J,p,sensorTau)
    i=x(1,:); v=x(3,:); z=x(6,:);
    R=p.R*(1+p.alpha*x(7,:));
    di=(V-R.*i-K*v)/p.L;
    dz=zeros(size(v));
    fric=p.b*v;
    switch p.friction
        case "off"
            fric(:)=0;
        case "coulomb"
            fric=fric+p.Fc*tanh(v/p.smooth);
        case {"stribeck","bristle"}
            bound=p.Fc+(p.Fs-p.Fc)*exp(-(v/p.vs).^2);
            if p.friction=="bristle"
                dz=v-abs(v).*p.sigma.*z./bound;
                fric=fric+p.sigma*z;
            else
                fric=fric+bound.*tanh(v/p.smooth);
            end
    end
    drive=K*i-fric;
    if p.elastic
        twist=x(2,:)-x(4,:);
        slip=v-x(5,:);
        if p.gap>0
            g=tanh(twist/p.gap);
            tau=p.spring*(twist-p.gap*g)+p.damper*g.^2.*slip;
        else
            tau=p.spring*twist+p.damper*slip;
        end
        dv=(drive-tau)/p.Ja;
        dw=tau./J;
    else
        dv=drive./(p.Ja+J);
        dw=dv;
        tau=J.*dw;
    end
    dT=double(p.thermal)*(R.*i.^2-p.cool*x(7,:))/p.heat;
    dx=[di;v;dv;x(5,:);dw;dz;dT;(i-x(8,:))/sensorTau];
end
