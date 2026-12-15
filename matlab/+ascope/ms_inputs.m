function [x,sgn,r]=ms_inputs(h,r,H,readI)
% Each token has 6 past channels, 4 known future targets, time, span, lag.
n=size(r,2);
sgn=sign(r(1,:)-reshape(h(end,1,:),1,n)); sgn(sgn==0)=1;
origin=reshape(r(1,:),1,1,n);
d=reshape(sgn,1,1,n);
h=h(:,1:6,:);
h(:,1:2,:)=(h(:,1:2,:)-origin).*d;
h(:,3,:)=h(:,3,:).*d;
if readI, h(:,6,:)=h(:,6,:).*d; else, h(:,6,:)=0; end
h=h./single([.6 .16 12 .006 1 5]);
if H==50
    past=h(end-49:end,:,:);
    age=(-50:-1)'; span=ones(50,1);
else
    earlier=mean(reshape(h(1:160,:,:),16,10,6,n),1);
    past=cat(1,reshape(earlier,10,6,n),h(161:end,:,:));
    age=[(-192.5:16:-48.5)';(-40:-1)']; span=[16*ones(10,1);ones(40,1)];
end
future=permute(reshape((r-r(1,:)).*sgn/.08,4,50,n),[2 1 3]);
clock=repmat(single([age/200 span/16 linspace(-1,0,50)']),1,1,n);
x=permute(cat(2,past,future,clock),[2 1 3]);
assert(all(isfinite(x),'all'));
end
