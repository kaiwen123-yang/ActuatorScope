function stats = p20_stress(root,work)
%P20_STRESS Paired simulations only. No device configuration or test commands.
% The same first 32 dev parents, no performance-based subset.
folder=fullfile(root,"dev","0000");
d=load(fullfile(folder,"inputs.mat"),"plan","u","gain","key","ref");
p=load(fullfile(folder,"labels.mat"),"params","mech","external","key");
assert(isequal(p.key,d.key))
ref=load(fullfile(work,"rk32","L4a_0000.mat"),"trace","key","prices","branchStats");
assert(isequal(ref.key,d.key))
cases=["match","bus48","no_ref_clip","no_decoupling","R_up25","L_low25", ...
    "flux_low10","warm40","inertia_up30","load_removed","load_pulse"];
rows=cell(numel(cases),1);
for j=1:numel(cases)
    label=cases(j);
    c=p20_config("L4a",32);
    params=p.params;
    ext=p.external;
    switch label
        case "bus48"
            c.bus=48;
        case "no_ref_clip"
            % Well above all pre-clipped servo requests. No actual device.
            c.currentLimit=20;
        case "no_decoupling"
            c.feedforward=0;
        case "R_up25"
            c.Rscale=1.25;
        case "L_low25"
            c.Lscale=.75;
        case "flux_low10"
            c.fluxScale=.9;
        case "warm40"
            c.initialRise=40;
        case "inertia_up30"
            params(:,5)=1.30*params(:,5);
        case "load_removed"
            ext(:)=0;
        case "load_pulse"
            % A paired external load begins 50 ms after the cut, absent in the fit.
            ext(:,291:330)=ext(:,291:330)+.20;
    end
    n=size(d.u,1); i=repmat((1:n)',7,1);
    cut=p20_sim(c,params,p.mech,d.u,zeros(n,1),ext(:,1:240));
    [~,y,stats0]=p20_sim(c,params(i,:),p.mech(i,:),reshape(d.plan,n*7,200), ...
        d.gain(:),ext(i,241:440),cut(i,:));
    a=reshape(y(:,:,1:3),n,7,200,3);
    delta=a-ref.trace;
    if label=="match"
        assert(isequal(ref.trace,a))
    elseif label=="load_pulse"
        assert(all(delta(:,:,1:50,:)==0,"all") && any(delta(:,:,51:end,2)~=0,"all"))
    elseif label=="bus48"
        known=load(fullfile(work,"rk32","L4b_0000.mat"),"trace");
        assert(isequal(known.trace,a))
    end
    prices=1000*sqrt(mean((a(:,:,:,1)-reshape(d.ref,n,1,200)).^2,3));
    [~,pick]=min(ref.prices,[],2);
    loss=prices(sub2ind(size(prices),(1:n)',pick))-min(prices,[],2);
    sample=reshape(sqrt(mean(reshape(delta,8,32,7,200,3).^2,[1 3 4])),32,3);
    sample(:,1)=sample(:,1)*1000;
    value=[n*7,median(sample),mean(sample),max(sample),mean(loss),nnz(loss>1e-9), ...
        nnz(loss>1),max(loss),nnz(stats0(:,10)>0),nnz(stats0(:,9)>0), ...
        max(stats0(:,1)),max(stats0(:,2)),max(stats0(:,4)),max(stats0(:,15))];
    rows{j}=[table(label),array2table(value,'VariableNames', ...
        {'branches','median_q_mrad','median_iq_A','median_shaft_Nm', ...
         'mean_q_mrad','mean_iq_A','mean_shaft_Nm','max_q_mrad','max_iq_A','max_shaft_Nm', ...
         'mean_cost_mrad','changed','costly_1','max_cost_mrad','voltage_limited', ...
         'current_capped','peak_i_A','peak_id_A','peak_tau_Nm','max_energy_J'})];
end
stats=vertcat(rows{:});
assert(all(stats.max_energy_J<1e-5))
end
