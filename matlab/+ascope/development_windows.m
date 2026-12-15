function [d,label]=development_windows(root,domain,fold)
% 1 predeclared event per trace. No pathway to the formal test fold.
arguments
    root
    domain (1,1) string {mustBeMember(domain,["v1","ideal","sampled"])}
    fold (1,1) string {mustBeMember(fold,["train","val"])}
end
if domain=="v1"
    base=fullfile(root,'data','raw','ak60_v1',fold);
    n=32+64*(fold=="train");
    cuts=1001*ones(n,1);
    pair=compose("V_%s_%03d",repmat(fold,n,1),ceil((1:n)'/2));
else
    base=fullfile(root,'data','raw','jitter_v2',domain,fold);
    idx=readtable(fullfile(root,'results','jitter_manifest.csv'),'TextType','string');
    m=idx(idx.split==fold & idx.source==domain,:);
    n=height(m);
    cuts=m.cut;
    pair=m.pair_id;
    assert(n==192 && isequal(m.local_column,(1:n)') && all(m.member(1:2:end)=="A"));
end
x=load(fullfile(base,'signals.mat'),'signals');
assert(size(x.signals,3)==n && isequal(pair(1:2:end),pair(2:2:end)));
past=zeros(50,5,n,'single');
plan=zeros(200,n,'single');
for k=1:n
    c=cuts(k);
    raw=x.signals(:,:,k);
    [z,r]=ascope.window(raw,c,50,200);
    raw(c:end,2:end)=NaN;
    raw(c+200:end,1)=NaN;
    raw(1:c-51,:)=NaN;
    [blocked,proposed]=ascope.window(raw,c,50,200);
    assert(isequal(z,blocked) && isequal(r,proposed));
    past(:,:,k)=z;
    plan(:,k)=r;
end
assert(isequal(plan(:,1:2:end),plan(:,2:2:end)));
d=struct('past',past,'plan',plan,'pair',pair(1:2:end));
if nargout>1
    y=load(fullfile(base,'truth.mat'),'truth');
    label=zeros(200,n);
    for k=1:n
        label(:,k)=y.truth(cuts(k)+(1:200),1,k);
    end
end
end
