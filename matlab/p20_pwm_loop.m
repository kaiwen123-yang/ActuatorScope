function result = p20_pwm_loop()
%P20_PWM_LOOP Offline electrical switching and moving mechanics, 120 ms each.
% Sampled FOC/PI, ideal two-level inverter, nonlinear two/three inertia.
% Auxiliary test, independent of the P19 controller and data files.
[bus,split,profile]=ndgrid([24 48],[0 .30],0:5);
bus=bus(:); split=split(:); profile=profile(:);
% Both controls recompute feedback. A common speed is not imposed.
ref=integrate(bus,split,profile,false,2);
coarse=integrate(bus,split,profile,true,1);
pwm=integrate(bus,split,profile,true,2);
rmsDiff=@(a,b) sqrt(mean((a-b).^2,2));
q=1000*rmsDiff(pwm.q,ref.q);
iq=rmsDiff(pwm.iq,ref.iq);
shaft=rmsDiff(pwm.shaft,ref.shaft);
qStep=1000*rmsDiff(pwm.q,coarse.q);
iqStep=rmsDiff(pwm.iq,coarse.iq);
tauStep=rmsDiff(pwm.shaft,coarse.shaft);
err=max(abs(pwm.energy));
assert(isfinite(err) && err<1e-5 && max(pwm.voltSeconds)<1e-10)
assert(all(pwm.q(profile==0,:)==0,'all') && all(pwm.iq(profile==0,:)==0,'all'))
assert(any(pwm.voltageHits>0),"No limit hits in extended stress set.")
assert(any(pwm.regen>0),"No negative power at the ideal voltage port.")
result=table(bus,split,profile,q,iq,shaft,qStep,iqStep,tauStep,pwm.voltageHits, ...
    pwm.peak,pwm.regen,pwm.copper,pwm.energy,pwm.voltSeconds, ...
    'VariableNames',{'bus_V','split','profile','dq_mrad','diq_A','dshaft_Nm', ...
    'refine_q_mrad','refine_iq_A','refine_shaft_Nm','voltage_limit_periods', ...
    'peak_dq_A','returned_J','copper_J','balance_J','volt_second_error_V'});
end

function out = integrate(bus,split,profile,switching,refine)
c=p20_config("L4a",32);
n=length(bus);
L=c.Ld;
psi=c.psi;
m=c.N*c.poles;
Ts=1/c.piRate;
samples=120*16;
Kp=2*pi*210*L; Ki=2*pi*210*c.R;
% [motor angle/speed, middle angle/speed, load angle/speed,
%  alpha current, beta current, temperature rise, dynamic friction]
x=zeros(n,10);
speed0=31*(profile==2 | profile==4)-31*(profile==3 | profile==5);
x(:,[2 4 6])=repmat(speed0,1,3);
x(split==0,4)=0;
dual=split==0;
Jm=c.J*(1-split);
Jg=c.J*split;
Jg(dual)=1;  % unused rows carry zero dynamics, avoid 0/0
links=1+double(~dual);
idx=zeros(n,1);
integ=complex(idx);
out.q=zeros(n,samples); out.iq=out.q; out.shaft=out.q;
out.peak=idx; out.voltageHits=idx; out.voltSeconds=idx;
out.copper=idx; out.energy=idx; out.regen=idx;
iqRef=idx; external=idx;
for tick=0:samples-1
    ms=floor(tick/16);
    if mod(tick,16)==0
        % Position and velocity targets are preassigned. High-speed cases
        % begin with moving masses to expose voltage headroom in a short run.
        goal=(profile==1)*(.18*(ms>=5)-.34*(ms>=50)+.16*(ms>=95)) ...
            +speed0*min(ms,40)*.001;
        % Retain profiles 0..3. Additional 4/5 request torque in the
        % direction of travel, because cruise-to-braking alone did not clip.
        goal=goal+.22*sign(speed0).*(profile>=4)*(ms<20);
        desired=speed0*(ms<40);
        external=.20*(ms>=35 && ms<65)*(profile==1) ...
            +.12*sign(speed0)*(ms<80);
        request=28*(goal-x(:,1))+.65*(desired-x(:,2));
        iqRef=min(5,max(-5,request/c.kt));
    end
    angle=m*x(:,1);
    omega=m*x(:,2);
    curr=complex(x(:,7),x(:,8)).*exp(-1i*angle);
    err=1i*iqRef-curr;
    cmd=Kp*err+integ+1i*omega.*(L*curr+psi);
    dq=cmd.*min(1,(bus/sqrt(3))./max(abs(cmd),realmin));
    integ=integ+Ts*(Ki*err+(c.R/L)*(dq-cmd));
    out.voltageHits=out.voltageHits+(abs(cmd)>bus/sqrt(3));
    ab=dq.*exp(1i*(angle+.5*omega*Ts));
    aa=real(ab); bb=sqrt(3)*imag(ab)/2;
    phase=[aa,-aa/2+bb,-aa/2-bb];
    duty=.5+(phase-.5*(max(phase,[],2)+min(phase,[],2)))./bus;
    assert(all(duty>=-1e-12 & duty<=1+1e-12,'all'))
    duty=min(1,max(0,duty));
    if switching
        edges=sort([idx,(1-duty)/2,(1+duty)/2,1+idx],2);
    else
        edges=[idx,1+idx];
    end
    meanVoltage=complex(idx); shaftSum=idx;
    for seg=1:size(edges,2)-1
        start=edges(:,seg); width=edges(:,seg+1)-start;
        if switching
            rails=bus.*(abs(start+width/2-.5)<duty/2);
            applied=(2*rails(:,1)-rails(:,2)-rails(:,3))/3 ...
                +1i*(rails(:,2)-rails(:,3))/sqrt(3);
        else
            applied=ab;
        end
        meanVoltage=meanVoltage+applied.*width;
        h=Ts*width/refine;
        for sub=1:refine
            [a,pa]=rhs(x,applied);
            [b,pb]=rhs(x+.5*h.*a,applied);
            [d,pd]=rhs(x+.5*h.*b,applied);
            [e,pe]=rhs(x+h.*d,applied);
            x=x+(h/6).*(a+2*b+2*d+e);
            energy=(h/6).*(pa+2*pb+2*pd+pe);
            shaftSum=shaftSum+energy(:,1);
            out.energy=out.energy+energy(:,2)-energy(:,3)-energy(:,4);
            out.regen=out.regen+max(0,-energy(:,2));
            out.copper=out.copper+energy(:,3);
            out.peak=max(out.peak,hypot(x(:,7),x(:,8)));
        end
    end
    out.voltSeconds=max(out.voltSeconds,abs(meanVoltage-ab));
    out.q(:,tick+1)=x(:,5);
    out.shaft(:,tick+1)=shaftSum/Ts;
    out.iq(:,tick+1)=imag(complex(x(:,7),x(:,8)).*exp(-1i*m*x(:,1)));
end
out.energy=abs(out.energy-.75*L*(x(:,7).^2+x(:,8).^2));
assert(all(isfinite(x),'all'))

    function [dx,port]=rhs(z,voltage)
        v=z(:,2);
        rot=exp(1i*m*z(:,1));
        i=complex(z(:,7),z(:,8));
        R=c.R*(1+c.tempCoeff*z(:,9));
        di=(voltage-R.*i-1i*psi*m*v.*rot)/L;
        torque=c.kt*imag(i.*conj(rot));
        cu=1.5*R.*abs(i).^2;
        cap=.08+.045*exp(-v.^2/.0144);
        memdot=14*v-14*abs(v).*z(:,10)./cap;
        middle=z(:,3:4);
        middle(dual,:)=z(dual,1:2);
        final=link(middle(:,1)-z(:,5),middle(:,2)-z(:,6));
        first=link(z(:,1)-z(:,3),v-z(:,4));
        first(dual)=final(dual);
        acceleration=(torque-z(:,10)-.012*v-first)./Jm;
        dx=[v,acceleration,z(:,4),(first-final)./Jg,z(:,6),(final-external)/.006, ...
            real(di),imag(di),(cu-.45*z(:,9))/12,memdot];
        port=[final,1.5*real(voltage.*conj(i)),cu,torque.*v];
    end

    function tau=link(delta,rate)
        gap=.0006./links;
        g=tanh(delta./gap);
        tau=links.*(160*(delta-gap.*g)+.28*g.^2.*rate);
    end
end
