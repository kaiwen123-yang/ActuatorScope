function summary = p20_report(root,work,output)
%P20_REPORT Verify stored MATLAB paths and aggregate once per physical parent.
% All "regret" fields measure disagreement between simulations, not hardware.
arguments
    root (1,1) string
    work (1,1) string
    output (1,1) string
end
assert(isfolder(output))
names=["L0","L1","L2","L3a","L3b","L4a","L4b","L4c"];
blocks=0:32:224;
panel=cell(8,8);
interaction=cell(8,1); convergence=panel;
for bn=1:8
    first=blocks(bn);
    folder=fullfile(root,"dev",sprintf('%04d',first));
    prior=load(fullfile(folder,"labels.mat"),"y","cut","key","terminal");
    source=fileread(fullfile(folder,"done.json"));
    base=read(work,32,"L2",first,source);
    assert(isequal(prior.key,base.key))
    mix=zeros(size(base.trace)); mixJ=zeros(size(base.prices));
    factor=[0 0 1 0 -1 -1 0 1];
    for j=1:numel(names)
        model=names(j);
        x=read(work,32,model,first,source);
        fine=read(work,64,model,first,source);
        assert(isequal(x.key,base.key,fine.key) && isequal(x.ref,base.ref,fine.ref))
        assert(isequal(x.sources,base.sources,fine.sources))
        if factor(j)~=0
            mix=mix+factor(j)*x.trace;
            mixJ=mixJ+factor(j)*x.prices;
        end
        panel{bn,j}=metrics(x,base,model);
        err=errors(x.trace-fine.trace);
        switchCost=costOf(x.prices,fine.prices);
        legacy=[NaN,NaN,NaN];
        if model=="L2"
            gap=abs(fine.trace-prior.y(:,:,:,[5 3 4]));
            legacy=reshape(max(gap,[],[1 2 3]),1,3);
            assert(max(legacy)<2e-8 && max(abs(fine.cut(:,1:19)-prior.cut),[],"all")<2e-8)
            assert(max(abs(fine.terminal(:,:,1:19)-prior.terminal),[],"all")<2e-8)
        end
        flagged=err(:,:,1)>.1 | err(:,:,2)>.01 | err(:,:,3)>.01;
        v=[first,max(err(:,:,1),[],"all"),max(err(:,:,2),[],"all"), ...
            max(err(:,:,3),[],"all"),nnz(flagged),nnz(switchCost>1e-9), ...
            max(switchCost),legacy,x.seconds,fine.seconds];
        convergence{bn,j}=[table(model),array2table(v,'VariableNames', ...
            {'first','max_q_mrad','max_iq_A','max_shaft_Nm','flags','costly_switches', ...
            'max_switch_mrad','p19_q_rad','p19_iq_A','p19_shaft_Nm','seconds32','seconds64'})];
    end
    z=errors(mix);
    a=parentRms(z(:,:,1)); b=parentRms(z(:,:,2)); c=parentRms(z(:,:,3));
    costs=reshape(mixJ,8,32,7);
    v=[double(base.key(1:8:end,2)),a,b,c,mean(costs(:,:,1),1).', ...
        mean(abs(costs),[1 3]).'];
    interaction{bn}=array2table(v,'VariableNames',{'parent','q_mrad','iq_A','shaft_Nm', ...
        'anchor_interaction_mrad','mean_abs_cost_interaction_mrad'});
end
parents=vertcat(panel{:});
pairs=vertcat(interaction{:});
checks=vertcat(convergence{:});
assert(height(parents)==2048 && height(pairs)==256 && height(checks)==64)
roll=cell(8,5);
for j=1:8
    for task=0:4
        sub=parents(parents.model==names(j) & (task==0 | parents.task==task),:);
        n=height(sub);
        assert(n==256/(1+3*(task>0)))
        v=[task,n,n*8,n*56,mean(sub.anchor_mrad),mean(sub.oracle_mrad), ...
            median(sub.dq_mrad),percentile(sub.dq_mrad),median(sub.diq_A),percentile(sub.diq_A), ...
            median(sub.dtau_Nm),percentile(sub.dtau_Nm),sum(sub.changed),sum(sub.costly_1), ...
            mean(sub.regret_mrad),max(sub.max_regret_mrad),max(sub.peak_i_A),max(sub.peak_tau_Nm), ...
            sum(sub.limited),sum(sub.current_capped),max(sub.peak_voltage_V),max(sub.request_V), ...
            max(sub.energy_J),max(sub.impulse_Nms),mean(sub.copper_J),mean(sub.returned_J)];
        row=array2table(v,'VariableNames',{'task','parents','histories','branches','anchor_mrad', ...
            'oracle_mrad','dq_median_mrad','dq95_mrad','di_median_A','di95_A','dtau_median_Nm', ...
            'dtau95_Nm','changed','costly_1','mean_regret_mrad','max_regret_mrad','peak_i_A', ...
            'peak_tau_Nm','voltage_limited','current_capped','peak_voltage_V','request_V', ...
            'max_energy_error_J','max_impulse_error_Nms','mean_copper_J','mean_returned_J'});
        model=names(j);
        if ~startsWith(model,"L4")
            row{1,["voltage_limited","current_capped","peak_voltage_V","request_V", ...
                "max_energy_error_J","mean_copper_J","mean_returned_J"]}=NaN;
        end
        roll{j,task+1}=[table(model),row];
    end
end
summary=vertcat(roll{:});
assert(all(summary.max_impulse_error_Nms<1e-9))
assert(all(summary.max_energy_error_J(startsWith(summary.model,"L4"))<1e-5))
writetable(parents,fullfile(output,"p20_parents.csv"))
writetable(pairs,fullfile(output,"p20_interactions.csv"))
writetable(checks,fullfile(output,"p20_convergence.csv"))
writetable(summary,fullfile(output,"p20_summary.csv"))
end

function x=read(work,steps,name,first,receipt)
x=load(fullfile(work,"rk"+steps,sprintf('%s_%04d.mat',name,first)));
assert(x.complete && isequal(x.receipt,receipt) && isequal(x.cfg,p20_config(name,steps)))
assert(isequal(size(x.trace),[256,7,200,3]) && all(isfinite(x.trace),"all"))
assert(all(isfinite(x.branchStats),"all"))
prices=1000*sqrt(mean((x.trace(:,:,:,1)-reshape(x.ref,256,1,200)).^2,3));
assert(isequal(prices,x.prices))
end

function e=errors(x)
e=reshape(sqrt(mean(x.^2,3)),256,7,3);
e(:,:,1)=1000*e(:,:,1);
end

function value=costOf(estimate,reference)
[~,idx]=min(estimate,[],2);
chosen=sub2ind(size(reference),(1:numel(idx))',idx);
value=reference(chosen)-min(reference,[],2);
end

function x=parentRms(v)
x=sqrt(mean(reshape(v,8,32,7).^2,[1 3])).';
end

function x=metrics(d,base,name)
model=repmat(name,32,1);
parent=double(d.key(1:8:end,2));
task=1+mod(parent,4);
e=errors(d.trace-base.trace);
r=costOf(base.prices,d.prices);
stats=d.branchStats;
avg=@(v) mean(reshape(v,8,32,[]),[1,3]).';
peak=@(v) max(reshape(v,8,32,[]),[],[1,3]).';
count=@(v) sum(reshape(v,8,32,[]),[1,3]).';
v=[avg(d.prices(:,1)),avg(min(d.prices,[],2)),parentRms(e(:,:,1)),parentRms(e(:,:,2)), ...
    parentRms(e(:,:,3)),count(r>1e-9),count(r>1),avg(r),peak(r),peak(stats(:,:,1)), ...
    peak(stats(:,:,4)),count(stats(:,:,10)>0),count(stats(:,:,9)>0), ...
    peak(stats(:,:,7)),peak(stats(:,:,6)),peak(stats(:,:,15)),peak(stats(:,:,16:17)), ...
    avg(stats(:,:,13)),avg(stats(:,:,12))];
x=[table(model,parent,task),array2table(v,'VariableNames',{'anchor_mrad','oracle_mrad', ...
    'dq_mrad','diq_A','dtau_Nm','changed','costly_1','regret_mrad','max_regret_mrad', ...
    'peak_i_A','peak_tau_Nm','limited','current_capped','peak_voltage_V','request_V', ...
    'energy_J','impulse_Nms','copper_J','returned_J'})];
end

function q=percentile(x)
x=sort(x);
u=1+.95*(length(x)-1);
q=x(floor(u))+(u-floor(u))*(x(ceil(u))-x(floor(u)));
end
