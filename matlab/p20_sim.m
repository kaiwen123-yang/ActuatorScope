function [s,y,diag] = p20_sim(c,p,b,u,gain,external,s)
%P20_SIM A purely numerical sampled-drive simulation. All angles reflected.
% p,b follow the P19 data dictionary. Rows are independent simulations.
% Call on a full history or a sequence starting at a 17 ms boundary.
% s(1:19) uses the P19 state order; 20:24 = middle angle/speed, Id, PI d/q.
% y channels: q end, Iq start, final shaft torque start, Id start, w end,
% drive angle start, effective motor torque start, heat rise end, maximum
% applied voltage vector in tick, torque request, actual held position.
n=size(p,1); ticks=size(u,2);
assert(size(p,2)==16 && isequal(size(b),[n 4]) && isequal(size(gain),[n 1]))
assert(isequal(size(u),[n ticks]) && isequal(size(external),size(u)) && ticks>0)
assert(all(isfinite([p,b,u,gain,external]),"all"))
assert(all(ismember(p(:,8),1:4)) && all(ismember(p(:,9),0:2)) && all(ismember(p(:,10),0:3)))
assert(~any(p(:,9)==2 & p(:,10)==1) && all(ismember(b(:,3),0:3)))
assert(all(p(:,[1 2 4 5 6 11 12 13 16])>0,"all") && all(p(:,7)>=0))
assert(all(b(:,1)>0 & b(:,2)>=0) && all(abs(p(:,14))<1))
assert(c.bus>0 && c.Rscale>0 && c.Lscale>0 && c.fluxScale>0 && c.currentLimit>0)
assert(mod(c.steps,c.piRate/1000)==0 && c.piRate==16000 && c.steps>0)
if nargin<7
    s=zeros(n,24);
    s(:,[1 3 7 11:20])=repmat(u(:,1),1,13);
    s(:,9)=c.initialRise;
end
assert(isequal(size(s),[n,24]) && all(isfinite(s),"all"))
% Midpoint is a physical state only at order 3. For other orders it is unused.
z=s(:,[1:5 9 10 20:22]);
Jm=c.J*(1-c.fraction); Jg=c.J*c.fraction; JL=p(:,5);
assert(c.order~=3 || (Jm>0 && Jg>0))
assert(abs(Jm+Jg-c.J)<1e-15)
isClosed=gain~=0; cascade=p(:,9)==2; integrate=p(:,9)~=0;
back=integrate & p(:,10)==0; clamp=integrate & p(:,10)==2;
lag=sub2ind(size(s),(1:n)',11+p(:,8));
count=max(1,c.order-1);
gap=p(:,7)/count; k=b(:,1)*count; damping=b(:,2)*count;
invGap=1./max(gap,1e-15);
nonzero=gap>0;
smooth=b(:,3)==1; dynamic=b(:,3)==0 | b(:,3)==3;
wear=double(b(:,3)==3).*b(:,4);
bw=2*pi*p(:,6); dt=.001/c.steps;
Ts=1/c.piRate; ratio=c.steps/(c.piRate/1000);
Ld=c.Ld*c.Lscale; Lq=c.Lq*c.Lscale; flux=c.psi*c.fluxScale;
maxV=c.bus/sqrt(3); mechScale=c.poles*c.N;
y=zeros(n,ticks,11);
voltageHits=zeros(n,1); refHits=voltageHits; torqueHits=refHits;
peakReq=refHits; peakI=refHits; peakSpeed=refHits; maxPowerErr=refHits;
peakId=refHits; peakTau=refHits; peakTwist=refHits;
peakV=refHits; sumPort=zeros(n,5); positive=refHits; returned=refHits;
vd=refHits; vq=refHits; iqRef=refHits; loadNm=refHits;
P0=Jm*z(:,2)+Jg*z(:,9)+JL.*z(:,4);
W0=.75*(Ld*z(:,10).^2+Lq*z(:,5).^2);
w0=z(:,4);
for tick=1:ticks
    cmd=u(:,tick);
    if mod(tick-1,17)==0
        seen=round(s(:,16)*1e4)*.0001;
        a=clip(cmd+gain.*(cmd-seen),.34);
        s(isClosed,17)=a(isClosed);
    end
    cmd(isClosed)=s(isClosed,17);
    eff=s(lag);
    s(:,13:15)=s(:,12:14); s(:,12)=cmd;
    s(:,11)=s(:,11)+p(:,11).*(eff-s(:,11));
    target=clip((s(:,11)-s(:,7))*1000,p(:,12));
    s(:,8)=s(:,8)+clip(target-s(:,8),.001*p(:,13));
    s(:,7)=s(:,7)+.001*s(:,8);
    er=s(:,7)-z(:,1);
    inner=clip(p(:,1)./p(:,2).*er,7)-z(:,2);
    raw=p(:,1).*er-p(:,2).*z(:,2);
    raw(cascade)=p(cascade,2).*inner(cascade);
    raw(integrate)=raw(integrate)+s(integrate,6);
    sat=clip(raw,p(:,4).*max(.6,1-p(:,15).*z(:,6)));
    torqueHits=torqueHits+(sat~=raw);
    dz=p(:,3).*er;
    dz(cascade)=p(cascade,3)*.031.*inner(cascade);
    dz(back)=dz(back)+18*(sat(back)-raw(back));
    dz(~integrate | (p(:,10)==1 & dz.*(raw-sat)>0))=0;
    s(:,6)=s(:,6)+.001*dz;
    s(clamp,6)=clip(s(clamp,6),.25*p(clamp,4).*max(.6,1-p(clamp,15).*z(clamp,6)));
    s(:,18:19)=s(:,[16 18]); s(:,16)=z(:,1);
    loadNm=external(:,tick);
    iqRef=sat/c.kt;
    if c.foc
        refHits=refHits+(abs(iqRef)>c.currentLimit);
        iqRef=clip(iqRef,c.currentLimit);
    end
    tickV=zeros(n,1);
    y(:,tick,[2 4 6 10 11])=reshape([z(:,5),z(:,10),z(:,1),sat,cmd],n,1,5);
    for sub=1:c.steps
        if c.foc && mod(sub-1,ratio)==0
            % PI integrators hold volts. Feed-forward uses the nominal model.
            we=mechScale*z(:,2);
            ed=-z(:,10); eq=iqRef-z(:,5);
            ud=s(:,23)+c.Ld*bw.*ed-c.feedforward*c.Lq*we.*z(:,5);
            uq=s(:,24)+c.Lq*bw.*eq+c.feedforward*we.*(c.Ld*z(:,10)+c.psi);
            requested=hypot(ud,uq);
            scale=min(1,maxV./max(requested,realmin));
            vd=ud.*scale; vq=uq.*scale;
            s(:,23)=s(:,23)+Ts*(c.R*bw.*ed+(c.R/c.Ld)*(vd-ud));
            s(:,24)=s(:,24)+Ts*(c.R*bw.*eq+(c.R/c.Lq)*(vq-uq));
            peakReq=max(peakReq,requested);
            tickV=max(tickV,hypot(vd,vq));
            voltageHits=voltageHits+(requested>maxV);
        end
        [k1,d1,tm]=rate(z);
        if sub==1
            y(:,tick,3)=d1(:,1);
            y(:,tick,7)=tm;
        end
        [k2,d2]=rate(z+(dt/2)*k1);
        [k3,d3]=rate(z+(dt/2)*k2);
        [k4,d4]=rate(z+dt*k3);
        z=z+(dt/6)*(k1+2*k2+2*k3+k4);
        ports=(dt/6)*(d1+2*d2+2*d3+d4);
        sumPort=sumPort+ports;
        positive=positive+max(ports(:,3),0);
        returned=returned+max(-ports(:,3),0);
        peakI=max(peakI,hypot(z(:,5),z(:,10)));
        peakId=max(peakId,abs(z(:,10)));
        peakSpeed=max(peakSpeed,abs(z(:,2)));
        peakTwist=max(peakTwist,abs(z(:,1)-z(:,3)));
        peakTau=max(peakTau,abs(d1(:,1)));
    end
    if c.nonlinear
        z(smooth,7)=capacity(z(smooth,2),p(smooth,:),wear(smooth)).*tanh(z(smooth,2)/.03);
        z(~(smooth|dynamic),7)=0;
    end
    y(:,tick,[1 5 8 9])=reshape([z(:,3),z(:,4),z(:,6),tickV],n,1,4);
    peakV=max(peakV,tickV);
    if c.foc
        W=.75*(Ld*z(:,10).^2+Lq*z(:,5).^2);
        maxPowerErr=max(maxPowerErr,abs(sumPort(:,3)-sumPort(:,4)-sumPort(:,5)-(W-W0)));
    end
end
s(:,[1:5 9 10 20:22])=z;
assert(all(isfinite(s),"all") && all(isfinite(y),"all"))
P=Jm*z(:,2)+Jg*z(:,9)+JL.*z(:,4);
impulse=.001*sum(external,2);
bal=abs(P-P0-sumPort(:,2)+impulse);
loadBal=abs(JL.*(z(:,4)-w0)-sumPort(:,1)+impulse);
assert(max([bal;loadBal])<1e-9 && max(peakV)<=maxV+1e-10)
diag=[peakI,peakId,peakSpeed,peakTau,peakTwist,peakReq,peakV, ...
    torqueHits/ticks,refHits/ticks,voltageHits/(ticks*16), ...
    positive,returned,sumPort(:,4),sumPort(:,5),maxPowerErr,bal,loadBal];
assert(all(isfinite(diag),"all"))

    function [kdot,d,tm] = rate(x)
        v=x(:,2); w=x(:,4); iq=x(:,5); id=x(:,10);
        if c.foc
            weNow=mechScale*v;
            R=c.R*c.Rscale*(1+c.tempCoeff*x(:,6));
            did=(vd-R.*id+weNow.*(Lq*iq))/Ld;
            diq=(vq-R.*iq-weNow.*(Ld*id+flux))/Lq;
            tm=1.5*mechScale*(flux+(Ld-Lq)*id).*iq;
            electric=1.5*(vd.*id+vq.*iq);
            copper=1.5*R.*(id.^2+iq.^2);
        else
            did=zeros(n,1);
            diq=bw.*(iqRef-iq);
            tm=c.kt*iq;
            electric=zeros(n,1);
            copper=.2975*iq.*iq;
        end
        if c.nonlinear
            cap=capacity(v,p,wear);
            friction=x(:,7);
            friction(smooth)=cap(smooth).*tanh(v(smooth)/.03);
            friction(~(dynamic|smooth))=0;
            dm=(14*v-14*abs(v).*x(:,7)./cap).*dynamic;
        else
            friction=zeros(n,1);
            dm=friction;
        end
        motor=tm-friction-.012*v;
        middleV=zeros(n,1); middleA=middleV;
        if c.order==1
            dw=(motor-loadNm)./(c.J+JL);
            dv=dw;
            shaft=JL.*dw+loadNm;
        elseif c.order==2
            shaft=link(x(:,1)-x(:,3),v-w);
            dv=(motor-shaft)/Jm;
            dw=(shaft-loadNm)./JL;
        else
            middleV=x(:,9);
            first=link(x(:,1)-x(:,8),v-middleV);
            shaft=link(x(:,8)-x(:,3),middleV-w);
            dv=(motor-first)/Jm;
            middleA=(first-shaft)/Jg;
            dw=(shaft-loadNm)./JL;
        end
        kdot=[v,dv,w,dw,diq,(copper-.45*x(:,6))/12,dm,middleV,middleA,did];
        d=[shaft,motor,electric,copper,tm.*v];
    end

    function torque = link(twist,slip)
        if c.nonlinear
            g=tanh(twist.*invGap);
            g(~nonzero)=1;
            torque=k.*(twist-gap.*g)+damping.*g.*g.*slip;
        else
            torque=k.*twist+damping.*slip;
        end
    end
end

function cap = capacity(v,p,wear)
cap=p(:,16).*(.08+.045*exp(-v.*v/.0144)).*(1+p(:,14).*(2*(v>=0)-1));
cap=cap.*max(.5,1-wear.*min(1,abs(v)/3));
end

function y = clip(x,b)
y=min(max(x,-b),b);
end
