function [sequence,hand,orient,plan]=forecast_inputs(d,h)
% Reflection is inferred only from the new request minus its predecessor.
% A positive reference change points in the positive local coordinate.
assert(ismember(h,[10 50]) && size(d.past,2)==5);
plan=double(d.plan);
p=double(d.past(end-h+1:end,:,:));
n=size(plan,2);
assert(isequal(size(p,1:3),[h 5 n]) && size(plan,1)==200);
ori=sign(plan(1,:)-reshape(p(end,1,:),1,n));
ori(ori==0)=1;
orient=ori;
a=reshape(ori,1,1,n);
origin=reshape(plan(1,:),1,1,n);
p(:,1:2,:)=(p(:,1:2,:)-origin).*a;
p(:,3,:)=p(:,3,:).*a;
future=(plan-plan(1,:)).*ori;
% Four contiguous upcoming requests for each of the 50 history slots.
% Short window is left padded with zeros; temporal indices fixed.
sequence=zeros(50,10,n,'single');
sequence(end-h+1:end,1:5,:)=single(p./[.5 .125 10 .002 1]);
sequence(:,6:9,:)=single(permute(reshape(future,4,50,n),[2 1 3])/.08);
sequence(:,10,:)=repmat(single(linspace(-1,0,50)'),1,1,n);
% Models below only see history features within h and the known reference.
q=reshape(p(:,2,:),h,n);
v=reshape(p(:,3,:),h,n);
u=reshape(p(:,1,:),h,n);
e=u-q;
recent=[q(end,:);mean(q(end-2:end,:),1);mean(q(end-5:end,:),1); ...
    mean(v(end-2:end,:),1);mean(v(end-6:end,:),1);u(end,:); ...
    reshape(p(end,4,:),1,n);reshape(p(end,5,:),1,n)];
hand=[recent; future([20 50 100 150 200],:)];
% Geometric summaries with no access to the true controller or to load.
for target={e,u,max(-.10,min(.10,e)),sign(e).*max(0,abs(e)-.10)}
    pulse=target{1};
    hand=[hand;mean(pulse,1);mean(pulse.^2,1);max(abs(pulse),[],1); ...
        mean(pulse.*linspace(-1,1,h)',1)]; %#ok<AGROW>
    for tau=[4 16]
        w=exp((1-h:0)/tau);
        hand=[hand;w*pulse/sum(w)]; %#ok<AGROW>
    end
end
assert(all(isfinite(hand),'all') && all(isfinite(sequence),'all'));
end
