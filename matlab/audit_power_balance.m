% Physical and numerical check only, no official trial data.
% Run from repository root: run('matlab/audit_power_balance.m')
auditPower(fileparts(fileparts(mfilename('fullpath'))));

function auditPower(root)
    p=ascope.parameters();
    assert(p.thermal && p.elastic && p.gap>0 && p.friction=="bristle");
    assert(p.delay==1 && p.Ts==0.001 && p.controller=="backcalc");
    % Independent development pulses and their exact sign mirrors.
    tick=(0:260)';
    positive=0.22*(tick>=17)-0.38*(tick>=48)+0.16*(tick>=99) ...
        +0.018*sin(2*pi*0.8*(tick-99)*p.Ts).*(tick>=99);
    direction=[1 -1 1 -1];
    cmd=positive*direction;
    rho=[0.625 0.625 0.875 0.875];
    p.inner=struct('hz',210);
    methods=["stage_RK4","substep_trap","current_tick_trap","log_hold_trap", ...
        "log_filtered_trap"];
    sub=[8 16 32 64];
    peak=zeros(4,5,4);
    rows=cell(numel(peak),1);
    for j=1:numel(sub)
        p.sub=sub(j);
        [E,W,absolute,V,states]=integrate(p,cmd,rho);
        ref=ascope.current_loop(p,cmd,rho,zeros(1,4));
        check=cat(3,ref.i,ref.a,ref.v,ref.q,ref.w,ref.bristle, ...
            ref.temp-p.ambient,ref.iSense,ref.integ,ref.iInt,ref.voltage);
        replay=max(abs(check-states),[],'all');
        assert(replay<1e-10 && all(isfinite(E),'all') && all(isfinite(W),'all'));
        assert(all(E>=-1e-12,'all') && all(absolute>1e-6));
        assert(all(abs(E(:,1:2:end)-E(:,2:2:end))<1e-12,'all'));
        assert(all(abs(V(:))<=p.vMax));
        for k=1:numel(methods)
            residual=diff(E,1,1)-W(:,:,k);
            running=cumsum(residual,1);
            maximum=max(abs(running),[],1);
            peak(j,k,:)=maximum;
            assert(max(abs(maximum(1:2:end)-maximum(2:2:end)))<1e-12);
            for c=1:4
                index=sub2ind(size(peak),j,k,c);
                rows{index}=table(rho(c),direction(c),p.inner.hz,p.sub, ...
                    p.Ts*1e6/p.sub,methods(k),numel(tick)-1,absolute(c), ...
                    E(end,c)-E(1,c),sum(W(:,c,k)),running(end,c), ...
                    maximum(c),maximum(c)/absolute(c), ...
                    sqrt(mean(residual(:,c).^2)),max(abs(V(:,c))), ...
                    nnz(abs(V(:,c))>=p.vMax),replay, ...
                    'VariableNames',{'load_ratio','direction','design_hz','sub', ...
                    'step_us','quadrature','intervals','abs_input_work_J', ...
                    'storage_change_J','net_work_J','end_defect_J','peak_defect_J', ...
                    'peak_over_abs_work','rms_tick_defect_J','max_abs_V', ...
                    'voltage_clip_ticks','public_replay_max_SI'});
            end
        end
    end
    report=vertcat(rows{:});
    assert(height(report)==80);
    assert(all(diff(peak(:,1:2,:),1,1)<0,'all'),'Substep quadrature did not converge.');
    assert(all(peak(2,1,:)<peak(2,2,:) & peak(2,2,:)<peak(2,3,:),'all'));
    assert(all(peak(2,3,:)<peak(2,4,:),'all'));
    disp(report(report.direction==1 & report.sub==16, ...
        {'load_ratio','quadrature','abs_input_work_J','peak_defect_J', ...
        'peak_over_abs_work','rms_tick_defect_J','public_replay_max_SI'}));
    writetable(report,fullfile(root,'results','power_balance.csv'));
end

function [E,W,absolute,Vlog,states]=integrate(p,cmd,rho)
    % Independent state integration at the same clocks as current_loop.
    [nt,n]=size(cmd);
    J=p.Jref*rho;
    period=p.Ts/4;
    dt=p.Ts/p.sub;
    kp=2*pi*p.inner.hz*p.L;
    ki=2*pi*p.inner.hz*p.R;
    x=zeros(8,n);
    inner=zeros(1,n); outer=inner; absolute=inner;
    E=zeros(nt,n);
    W=zeros(nt-1,n,5);
    Vlog=zeros(4*(nt-1),n);
    states=zeros(nt,n,11);
    for k=1:nt
        E(k,:)=storage(x,J,p);
        e=cmd(max(1,k-1),:)-x(2,:);
        raw=p.kp*e-p.kd*x(3,:)+outer;
        u=min(p.uMax,max(-p.uMax,raw));
        xLog=x;
        for m=1:4
            error=u/p.K-x(8,:);
            unclipped=kp*error+inner;
            V=min(p.vMax,max(-p.vMax,unclipped));
            if m==1
                firstV=V;
                states(k,:,:)=reshape([x;outer;inner;V]',1,n,11);
                if k==nt
                    break
                end
            end
            start=x;
            Vlog((k-1)*4+m,:)=V;
            inner=inner+period*(ki*error+900*(V-unclipped));
            for step=1:p.sub/4
                a=x;
                k1=rate(a,V,J,p);
                b=x+dt/2*k1;
                k2=rate(b,V,J,p);
                c=x+dt/2*k2;
                k3=rate(c,V,J,p);
                d=x+dt*k3;
                k4=rate(d,V,J,p);
                x=x+dt/6*(k1+2*k2+2*k3+k4);
                % Integrate supplied power minus separate nonnegative losses.
                W(k,:,1)=W(k,:,1)+dt/6*(powerNet(a,V,p)+2*powerNet(b,V,p) ...
                    +2*powerNet(c,V,p)+powerNet(d,V,p));
                W(k,:,2)=W(k,:,2)+dt/2*(powerNet(a,V,p)+powerNet(x,V,p));
                absolute=absolute+dt/6*abs(V).*(abs(a(1,:))+2*abs(b(1,:)) ...
                    +2*abs(c(1,:))+abs(d(1,:)));
            end
            W(k,:,3)=W(k,:,3)+period/2*(powerNet(start,V,p)+powerNet(x,V,p));
        end
        if k<nt
            % Use only the first held voltage as if it covered the full ms.
            W(k,:,4)=p.Ts/2*(powerNet(xLog,firstV,p)+powerNet(x,firstV,p));
            proxy=x;
            proxy(1,:)=proxy(8,:);
            xLog(1,:)=xLog(8,:);
            W(k,:,5)=p.Ts/2*(powerNet(xLog,firstV,p)+powerNet(proxy,firstV,p));
        end
        outer=outer+p.Ts*(p.ki*e+p.aw*(u-raw));
    end
end

function E=storage(x,J,p)
    % Magnetic, two kinetic, nonlinear spring and bristle energies only.
    twist=x(2,:)-x(4,:);
    s=abs(twist/p.gap);
    logCosh=s+log1p(exp(-2*s))-log(2);
    spring=p.spring*(0.5*twist.^2-p.gap^2*logCosh);
    E=0.5*(p.L*x(1,:).^2+p.Ja*x(3,:).^2+J.*x(5,:).^2 ...
        +p.sigma*x(6,:).^2)+spring;
end

function P=powerNet(x,V,p)
    % No state derivatives are used in this independent power calculation.
    i=x(1,:); v=x(3,:); w=x(5,:);
    copper=p.R*(1+p.alpha*x(7,:)).*i.^2;
    damper=p.damper*(tanh((x(2,:)-x(4,:))/p.gap).*(v-w)).^2;
    bound=p.Fc+(p.Fs-p.Fc)*exp(-(v/p.vs).^2);
    drag=p.b*v.^2+abs(v).*(p.sigma*x(6,:)).^2./bound;
    P=V.*i-copper-damper-drag;
end

function torque=shaft(x,p)
    d=x(2,:)-x(4,:);
    gate=tanh(d/p.gap);
    torque=p.spring*(d-p.gap*gate)+p.damper*gate.^2.*(x(3,:)-x(5,:));
end

function dx=rate(x,V,J,p)
    i=x(1,:); v=x(3,:); z=x(6,:);
    R=p.R*(1+p.alpha*x(7,:));
    di=(V-R.*i-p.K*v)/p.L;
    limit=p.Fc+(p.Fs-p.Fc)*exp(-(v/p.vs).^2);
    dz=v-abs(v).*p.sigma.*z./limit;
    tau=shaft(x,p);
    dv=(p.K*i-(p.b*v+p.sigma*z)-tau)/p.Ja;
    dt=(R.*i.^2-p.cool*x(7,:))/p.heat;
    dx=[di;v;dv;x(5,:);tau./J;dz;dt;(i-x(8,:))/80e-6];
end
