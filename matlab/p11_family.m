function result = p11_family(fixture)
% Independent synthetic servo check. No device calls or workspace scripts.
if nargin < 1
    fixture = fullfile("local","p11","family","cross.mat");
end
data = load(fixture,"params","plan","gain","u","cut","labels","ref");
n = size(data.u,1);
assert(n == 32 && size(data.u,2) == 240);
s = zeros(n,19);
s(:,[1 3 7 11:19]) = repmat(data.u(:,1),1,12);
for t = 1:240
    s = advance(s,data.params,data.u(:,t),zeros(n,1),t-1);
end
ds = max(abs(s-data.cut),[],2);
assert(max(ds) < 2e-9);
pred = zeros(n,7,200);
for j = 1:7
    z = s;
    for t = 1:200
        z = advance(z,data.params,data.plan(:,j,t),data.gain(:,j),t-1);
        pred(:,j,t) = z(:,3);
    end
end
diff = pred-data.labels;
assert(max(abs(diff),[],'all') < 2e-9);
[~,predicted] = min(mean((pred-reshape(data.ref,n,1,200)).^2,3),[],2);
[~,actual] = min(mean((data.labels-reshape(data.ref,n,1,200)).^2,3),[],2);
rows = zeros(4,6);
for k = 1:4
    ix = (k-1)*8+(1:8);
    rows(k,:) = [k 8 56 max(ds(ix)) max(abs(diff(ix,:,:)),[],'all') sum(predicted(ix)~=actual(ix))];
end
result = array2table(rows,'VariableNames',{'task','histories','trajectories','max_state_abs','max_q_rad','changed'});
end

function x = advance(s,p,u,gain,t)
clip = @(y,b) min(max(y,-b),b);
a = s(:,1); v = s(:,2); q = s(:,3); w = s(:,4);
i = s(:,5); z = s(:,6); pos = s(:,7); speed = s(:,8);
heat = s(:,9); mem = s(:,10); low = s(:,11);
eff = s(sub2ind(size(s),(1:size(s,1))',11+p(:,8)));
held = s(:,17);
closed = gain~=0;
if mod(t,17)==0
    newref = clip(u+gain.*(u-s(:,16)),.34);
    held(closed) = newref(closed);
end
u(closed) = held(closed);
low = low + p(:,11).*(eff-low);
speed = speed+clip(clip(1000*(low-pos),p(:,12))-speed,.001*p(:,13));
pos = pos+.001*speed;
err = pos-a;
inner = clip(p(:,1)./p(:,2).*err,7)-v;
raw = p(:,1).*err-p(:,2).*v;
casc = p(:,9)==2;
raw(casc) = p(casc,2).*inner(casc);
raw = raw+(p(:,9)~=0).*z;
lim = p(:,4).*max(.6,1-p(:,15).*heat);
torque = clip(raw,lim);
dz = p(:,3).*err;
dz(casc) = p(casc,3)*.031.*inner(casc);
dz = dz+18*(p(:,10)==0).*(torque-raw);
dz((p(:,10)==1 & dz.*(raw-torque)>0) | p(:,9)==0) = 0;
z = z+.001*dz;
cl = p(:,10)==2;
z(cl) = clip(z(cl),.25*lim(cl));
last = a;
dt = .00025;
for step = 1:4
    i = i+(1-exp(-2*pi*p(:,6)*dt)).*(torque/.5994-i);
    G = tanh((a-q)./max(p(:,7),1e-15));
    G(p(:,7)==0) = 1;
    tau = 160*(a-q-p(:,7).*G)+.28*G.^2.*(v-w);
    cap = p(:,16).*(.08+.045*exp(-v.^2/.0144)).*(1+p(:,14).*(2*(v>=0)-1));
    mem = (mem+14*dt*v)./(1+14*dt*abs(v)./cap);
    v = v+dt*(.5994*i-tau-mem-.012*v)/.0008766;
    w = w+dt*tau./p(:,5);
    a = a+dt*v;
    q = q+dt*w;
    heat = heat+dt*(.2975*i.^2-.45*heat)/12;
end
x = [a,v,q,w,i,z,pos,speed,heat,mem,low,u,s(:,12:14),last,held,s(:,16),s(:,18)];
end
