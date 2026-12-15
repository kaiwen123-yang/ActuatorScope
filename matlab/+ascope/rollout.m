function y = rollout(p,command,ratio,q0)
% Columns are independent virtual axes. No hardware connection.
% t(k) is before command(k) is applied. Command is held until t(k+1).
[nt,n] = size(command);
q0 = reshape(q0,1,[]);
loadJ = p.Jref*reshape(ratio,1,[]);
assert(numel(q0)==n && numel(loadJ)==n && all(loadJ>0));
assert(all(isfinite(command),'all') && p.Ts>0 && p.sub>=1 && p.sub==fix(p.sub));
assert(p.delay==fix(p.delay) && p.delay>=0 && p.delay<nt);
assert(any(p.controller==["none","integrate","backcalc","conditional"]));
assert(any(p.friction==["off","viscous","coulomb","stribeck","bristle"]));
assert(p.K>0 && p.R>0 && p.L>0 && p.Ja>0 && p.gap>=0);
% State order: i, rotor/N position and speed, load position and speed,
% bristle deflection, temperature rise. Thermal state is a proxy.
x=zeros(7,n);
x(2,:)=q0;
x(4,:)=q0;
integ=zeros(1,n);
h=p.Ts/p.sub;
Y=zeros(nt,n,15);
for k=1:nt
    if k<=p.delay
        applied=q0;
    else
        applied=command(k-p.delay,:);
    end
    e=applied-x(2,:);
    raw=p.kp*e-p.kd*x(3,:)+integ;
    u=max(-p.uMax,min(p.uMax,raw));
    demand=u/p.K;
    % Hold the target current. The voltage loop runs within each substep.
    [~,tau,fric,voltage]=flow(x,demand,loadJ,p);
    Y(k,:,:)=reshape([x;integ;applied;raw;u;tau;fric;voltage;demand]',1,n,15);
    if k==nt
        break
    end
    switch p.controller
        case "none"
            integ(:)=0;
        case "integrate"
            integ=integ+p.Ts*p.ki*e;
        case "conditional"
            integ=integ+p.Ts*p.ki*e.*((raw-u).*e<=0);
        case "backcalc"
            integ=integ+p.Ts*(p.ki*e+p.aw*(u-raw));
    end
    for j=1:p.sub
        a=flow(x,demand,loadJ,p);
        b=flow(x+(h/2)*a,demand,loadJ,p);
        c=flow(x+(h/2)*b,demand,loadJ,p);
        d=flow(x+h*c,demand,loadJ,p);
        x=x+(h/6)*(a+2*b+2*c+d);
    end
end
assert(all(isfinite(Y),'all'),'Non-finite virtual axis state.');
names=["i","a","v","q","w","bristle","temp","integ","applied", ...
    "raw","u","tau","fric","voltage","demand"];
for k=1:numel(names)
    y.(names(k))=Y(:,:,k);
end
y.temp=y.temp+p.ambient;
end

function [dx,tau,friction,V] = flow(x,demand,J,p)
i=x(1,:); v=x(3,:); z=x(6,:);
R=p.R*(1+p.alpha*x(7,:));
% Use one power-conjugate equivalent constant on the output coordinate.
emf=p.K*v;
V=max(-p.vMax,min(p.vMax,R.*demand+emf));
di=(V-R.*i-emf)/p.L;
dz=zeros(size(v));
friction=p.b*v;
switch p.friction
    case "off"
        friction(:)=0;
    case "coulomb"
        friction=friction+p.Fc*tanh(v/p.smooth);
    case "stribeck"
        bound=p.Fc+(p.Fs-p.Fc)*exp(-(v/p.vs).^2);
        friction=friction+bound.*tanh(v/p.smooth);
    case "bristle"
        bound=p.Fc+(p.Fs-p.Fc)*exp(-(v/p.vs).^2);
        dz=v-abs(v).*p.sigma.*z./bound;
        friction=friction+p.sigma*z;
end
drive=p.K*i-friction;
if p.elastic
    twist=x(2,:)-x(4,:);
    slip=v-x(5,:);
    if p.gap>0
        gate=tanh(twist/p.gap);
        tau=p.spring*(twist-p.gap*gate)+p.damper*gate.^2.*slip;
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
dx=[di;v;dv;x(5,:);dw;dz;dT];
end
