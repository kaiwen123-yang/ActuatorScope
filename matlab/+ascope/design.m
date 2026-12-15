function d = design(root)
%DESIGN AS-007 paired position requests for a virtual axis. No plant data.
%   Each pair shares an initial angle, sign, dither scale, phase and split.
%   Read d.command(:,j) in rad at d.t in s. Only the source axis may
%   consume the scenario parameters as plant settings.
    plan = readtable(fullfile(root,'experiments','phase1','scenarios.csv'), ...
        'TextType','string','VariableNamingRule','preserve');
    plan = sortrows(plan,'scenario_id');
    levels = [plan.J_load_over_J_ref plan.peak_speed_rad_s plan.frequency_Hz];
    counts = [plan.train_pairs plan.val_pairs plan.test_pairs];
    assert(isequal(plan.scenario_id,compose("S%03d",(1:27)')));
    assert(all(ismember(levels(:,1),[0.5 1 1.5])) && ...
           all(ismember(levels(:,2),[0.25 0.5 0.75])) && ...
           all(ismember(levels(:,3),[0.5 1 2])) && ...
           size(unique(levels,'rows'),1)==27,'Unexpected scenario grid.');
    high = levels==[1.5 0.75 2];
    id = ~any(high,2);
    assert(isequal(counts,[6*id 2*id 2*ones(27,1)]) && ...
           isequal(plan.total_trajectories,2*sum(counts,2)) && ...
           isequal(plan.test_subset=="ID",id),'Invalid split or pair counts.');
    omega = 2*pi*levels(:,3);
    assert(all(abs(plan.amplitude_rad.*omega-levels(:,2))<1e-12) && ...
        all(abs(plan.peak_acceleration_rad_s2-omega.*levels(:,2))<1e-12));

    % Stable keys are independent of CSV row order and plant RNG state.
    folds = ["train" "val" "test"];
    n = sum(counts,'all');
    pair = strings(n,1);
    group = strings(n,1);
    scenario = zeros(n,1);
    seeds = zeros(n,1);
    initial = zeros(n,1);
    direction = zeros(n,1);
    tick = (0:6000)';
    t = tick*1e-3;
    command = zeros(numel(t),2*n);
    tau = (tick(tick>=1000)-1000)*1e-3;
    p = 0;
    for i = 1:height(plan)
        % Flip assignment across the three grid dimensions and splits.
        parity = 2*levels(i,1)-1 + 4*levels(i,2)-1 + log2(2*levels(i,3));
        for f = 1:3
            for r = 1:counts(i,f)
                p = p+1;
                cols = [2*p-1 2*p];
                scenario(p) = i;
                group(p) = folds(f);
                pair(p) = plan.scenario_id(i)+"_"+folds(f)+compose("_%02d",r);
                seeds(p) = 700000+100*i+10*f+r;
                stream = RandStream('mt19937ar','Seed',seeds(p));
                u = 2*rand(stream,3,1)-1;
                q = 0.03*u(1);
                phi = 0.60*u(2);
                scale = 1+0.02*u(3);
                signAfter = (-1)^(parity+f+r);
                direction(p) = signAfter;
                initial(p) = q;
                strong = (f==1 && r<=4) || (f~=1 && r==1);
                if strong
                    offset = [0.37 0.55 0.55];
                else
                    offset = [0.035 0.065 0.050];
                end
                command(1:982,cols) = q;
                command(983:990,cols) = repmat(q-signAfter*scale*offset(1:2),8,1);
                command(991:1000,cols) = q-signAfter*scale*offset(3);
                y = q+signAfter*plan.amplitude_rad(i)*(sin(omega(i)*tau+phi)-sin(phi));
                command(1001:end,cols) = [y y];
            end
        end
    end

    idx = repelem((1:n)',2);
    row = scenario(idx);
    pair_id = pair(idx);
    member = repmat(["A";"B"],n,1);
    trace_id = pair_id+"_"+member;
    scenario_id = plan.scenario_id(row);
    split = group(idx);
    seed = seeds(idx);
    ratio = levels(row,1);
    speed = levels(row,2);
    freq = levels(row,3);
    q0 = initial(idx);
    reversal_sign = direction(idx);
    d.t = t;
    d.command = command;
    d.meta = table(trace_id,pair_id,scenario_id,split,member,seed,ratio, ...
        speed,freq,q0,reversal_sign);
end
