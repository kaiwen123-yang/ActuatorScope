function verify_orth(folder)
% AS-010OV. Independently reconstruct the paired analysis from public CSV only.
% From repository root: addpath('matlab'); verify_orth()
if nargin == 0
    folder=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results');
end
counts=readmatrix(fullfile(folder,'orth_draws.csv'),'NumHeaderLines',1);
assert(isequal(size(counts),[2000,48]) && all(isfinite(counts),'all'));
assert(all(counts>=0 & counts==fix(counts),'all') && all(sum(counts,2)==48));
weights=counts/48;
base=verifyPanel(folder,"orth_score",weights);
if isfile(fullfile(folder,'active_score.csv'))
    active=verifyPanel(folder,"active_score",weights);
    assert(isequal(base.parents,active.parents));
    same=active.checks(active.checks.panel=="pred",:);
    for i=1:height(same)
        a=base.checks(base.checks.model==same.model(i) & base.checks.seed==same.seed(i),:);
        assert(height(a)==1 && a.qhat_sha256==same.qhat_sha256(i) && ...
            a.choice_sha256==same.choice_sha256(i) && a.estimate_sha256==same.estimate_sha256(i));
    end
    vs=loadCsv(folder,"active_score_vs_zero");
    assert(all(vs.model==vs.reference | (ismember(vs.model,["fixed","random"]) & vs.reference=="both")));
    checkComparisons(vs,active,base,weights,8);
    probes=loadCsv(folder,"active_score_probes");
    assert(all(sum(probes{:,["probe0","probe1","probe2","probe3"]},2)==probes.parent_sources));
    assert(all(probes.parent_sources==48+144*ismember(probes.group,["seen","novel"])+336*(probes.group=="all")));
    assert(all(probes{probes.model=="fixed",["probe0","probe1","probe2","probe3"]}==0 | ...
        probes{probes.model=="fixed",["probe0","probe1","probe2","probe3"]}== ...
        probes.parent_sources(probes.model=="fixed"),'all'));
    fprintf('Active vs zero: %d contrasts, %d probe counts verified.\n',height(vs),height(probes))
end
end

function t=loadCsv(folder,name)
t=readtable(fullfile(folder,name+".csv"),'TextType','string','VariableNamingRule','preserve');
end

function check(a,b)
assert(isequal(size(a),size(b)) && all(isfinite(a),'all') && all(isfinite(b),'all'));
assert(all(abs(a-b)<1e-7,'all'),'Public estimates inconsistent');
end

function [lo,hi]=limits(w,x)
% Reproduce NumPy's linear interpolation at (n-1)*p, one column per statistic.
lo=zeros(size(x,2),1); hi=lo;
for start=1:128:size(x,2)
    cols=start:min(start+127,size(x,2));
    sorted=sort(w*x(:,cols),1);
    at=1+(size(sorted,1)-1)*[.025 .975];
    frac=(at-floor(at))';
    values=(1-frac).*sorted(floor(at),:)+frac.*sorted(ceil(at),:);
    lo(cols)=values(1,:)'; hi(cols)=values(2,:)';
end
end

function panel=verifyPanel(folder,tag,w)
rd=@(suffix) loadCsv(folder,tag+suffix);
a=rd(""); p=rd("_parents"); runs=rd("_runs"); c=rd("_comparisons");
e=rd("_effects"); checks=rd("_checks");
sources=["base","gear","filter","both","unseen","unseen_gear","unseen_filter","unseen_both"];
fields=["regret","q_all","q0","effect","friction_mae"];
parents=unique(p.parent_id);
models=unique(a.model);
active=tag=="active_score";
assert(numel(parents)==48 && numel(models)==12-4*active && height(checks)==30+4*active);
assert(height(a)==22*numel(models) && height(p)==2*8*48*numel(models));
assert(height(runs)==22*(30-10*active));
assert(all(checks.max_prefix_rad<1e-6 & checks.choices==3072 & checks.prefix_checks==24576));
assert(all(a.parents==48 & a.fixed=="small-"));
assert(numel(unique(a.model+"|"+a.view+"|"+a.group))==height(a));
bank=nan(48,height(a),numel(fields));
for model=reshape(models,1,[])
    for view=["nominal","stress"]
        sub=p(p.model==model & p.view==view,:);
        assert(height(sub)==384 && isequal(sub.parent_id,repmat(parents,8,1)));
        assert(isequal(sub.source,repelem(sources',48)));
        cube=reshape(sub{:,fields},48,8,[]);
        hasFriction=~ismember(model,["na","kernel","na_dec"]);
        assert(all(isfinite(cube(:,:,5))==hasFriction,'all'));
        for k=find(a.model==model & a.view==view)'
            name=a.group(k);
            if name=="all", ix=1:8;
            elseif name=="seen", ix=1:4;
            elseif name=="novel", ix=5:8;
            else, ix=find(sources==name);
            end
            assert(~isempty(ix) && a.traces(k)==48*4*numel(ix) && 2*a.pairs(k)==a.traces(k));
            bank(:,k,:)=mean(cube(:,ix,:),2);
            r=runs(runs.model==model & runs.view==view & runs.group==name,:);
            assert(height(r)==a.seeds(k) && numel(unique(r.seed))==height(r));
            keys=fields(1:4+hasFriction);
            check(a{k,keys},mean(r{:,keys},1));
            check(a{k,keys+"_p95"},mean(r{:,keys+"_p95"},1));
            check(a{k,keys+"_worst"},max(r{:,keys+"_worst"},[],1));
            check(a.worse_original(k),mean(r.worse_original));
        end
    end
end
for j=1:numel(fields)
    f=fields(j);
    take=isfinite(a.(f));
    assert(isequal(take,all(isfinite(bank(:,:,j)),1)'));
    x=bank(:,take,j);
    [lo,hi]=limits(w,x);
    check(a.(f)(take),mean(x,1)');
    check(a.(f+"_lo")(take),lo); check(a.(f+"_hi")(take),hi);
end
panel=struct('summary',a,'fields',fields,'parents',parents,'bank',bank,'checks',checks);
checkComparisons(c,panel,panel,w,15-8*active);
verifyEffects(e,panel,w,sources);
fprintf('%s: %d summary rows, %d parent rows, %d model differences, %d factor effects verified.\n', ...
    tag,height(a),height(p),height(c),height(e))
end

function [x,i]=lookup(panel,model,view,group,metric)
a=panel.summary;
[ok,i]=ismember(model+"|"+view+"|"+group,a.model+"|"+a.view+"|"+a.group);
assert(all(ok));
[ok,j]=ismember(metric,panel.fields); assert(all(ok));
x=reshape(panel.bank,48,[]);
x=x(:,i+(j-1)*height(a));
end

function checkComparisons(c,test,ref,w,n)
assert(height(unique(c(:,["model","reference"])))==n);
assert(height(unique(c(:,["model","reference","view","group","metric"])))==height(c));
[x,i]=lookup(test,c.model,c.view,c.group,c.metric);
[y,j]=lookup(ref,c.reference,c.view,c.group,c.metric);
check(c.result,mean(x,1)'); check(c.baseline,mean(y,1)');
[lo,hi]=limits(w,x-y);
check(c.delta,mean(x-y,1)'); check(c.lo,lo); check(c.hi,hi);
for f=test.fields
    take=c.metric==f;
    for suffix=["_p95","_worst"]
        u=test.summary.(f+suffix)(i(take));
        v=ref.summary.(f+suffix)(j(take));
        check(c.(extractAfter(suffix,1)+"_delta")(take),u-v);
    end
end
end

function verifyEffects(e,panel,w,sources)
assert(all(ismember(e.group,["novel","seen"])));
names=["gear","gear_with_filter","filter","filter_with_gear","gear_marginal","filter_marginal","interaction"];
assert(height(unique(e(:,["model","view","group","factor","metric"])))==height(e));
assert(all(ismember(e.factor,names)));
values=cell(1,4);
for k=1:4
    id=k+4*(e.group=="novel");
    values{k}=lookup(panel,e.model,e.view,reshape(sources(id),[],1),e.metric);
end
gear=values{2}-values{1}; gear2=values{4}-values{3};
filter0=values{3}-values{1}; filter1=values{4}-values{2};
allTerms={gear,gear2,filter0,filter1,(gear+gear2)/2,(filter0+filter1)/2,gear2-gear};
check(gear2-gear,filter1-filter0);
diffs=zeros(size(gear));
for k=1:numel(names)
    take=e.factor==names(k);
    diffs(:,take)=allTerms{k}(:,take);
end
[lo,hi]=limits(w,diffs);
check(e.delta,mean(diffs,1)'); check(e.lo,lo); check(e.hi,hi);
end
