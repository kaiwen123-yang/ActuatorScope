% AS-007. Verify the design only, including held-out request structure.
% No generated plant responses, simulator calls, model fitting or file writes.
verifyCommands(fileparts(fileparts(mfilename('fullpath'))));

function verifyCommands(root)
    state = rng;
    d = ascope.design(root);
    assert(isequal(d,ascope.design(root)) && isequal(rng,state), ...
        'Generation must be reproducible without changing the global RNG.');
    m = d.meta;
    a = 1:2:235;
    b = a+1;
    assert(isequal(size(d.t),[6001 1]) && max(abs(d.t-(0:6000)'/1000))<1e-12);
    assert(isequal(size(d.command),[6001 236]) && all(isfinite(d.command),'all'));
    assert(height(m)==236 && isequal(string(m.Properties.VariableNames), ...
        ["trace_id" "pair_id" "scenario_id" "split" "member" "seed" ...
        "ratio" "speed" "freq" "q0" "reversal_sign"]));
    assert(isstring(m{:,1:5}) && isa(m{:,6:end},'double') && ...
        all(isfinite(m{:,6:end}),'all') && ~any(ismissing(m),'all'));
    assert(all(m.member(a)=="A" & m.member(b)=="B"));
    shared = [2:4 6:11];
    assert(isequal(m(a,shared),m(b,shared)) && ...
        numel(unique(m.trace_id))==236 && numel(unique(m.pair_id))==118);
    assert(all(m.trace_id==m.pair_id+"_"+m.member) && ...
        numel(unique(m.seed))==118 && numel(unique(m.q0))==118);
    assert(all(abs(m.reversal_sign)==1 & abs(m.q0)<=0.03));

    % Recount every scenario and verify that all high factors are held out.
    t = readtable(fullfile(root,'experiments','phase1','scenarios.csv'), ...
        'TextType','string','VariableNamingRule','preserve');
    sets = ["train" "val" "test"];
    counts = [t.train_pairs t.val_pairs t.test_pairs];
    high = (m.ratio>1 | m.speed>0.5 | m.freq>1);
    assert(all(m.split(high)=="test") && nnz(high)==76);
    assert(isequal(sum(m.split==sets,1),[96 32 108]));
    strong = abs(d.command(983,:)'-m.q0)>0.2;
    for i = 1:height(t)
        rows = m.scenario_id==t.scenario_id(i);
        assert(all(m.ratio(rows)==t.J_load_over_J_ref(i) & ...
            m.speed(rows)==t.peak_speed_rad_s(i) & m.freq(rows)==t.frequency_Hz(i)));
        for j = 1:3
            use = rows & m.split==sets(j) & m.member=="A";
            assert(nnz(use)==counts(i,j) && sum(m.reversal_sign(use))==0);
            assert(nnz(strong & use)==counts(i,j)*(0.5+(j==1)/6));
        end
    end
    assert(nnz(strong(a))==67);
    assert(all(d.command(1:982,:)==m.q0','all'));
    assert(all(d.command(983:990,a)~=d.command(983:990,b),'all'));
    assert(isequal(d.command(991:end,a),d.command(991:end,b)));
    assert(all(diff(d.command(983:990,:))==0,'all') && ...
           all(diff(d.command(991:1000,:))==0,'all'));
    pre = (m.q0'-d.command([983 991],:)).*m.reversal_sign';
    target = [0.035 0.065 0.050] + double(strong(a)).*[0.335 0.485 0.5];
    scales = [pre(1,a)' pre(1,b)' pre(2,a)']./target;
    assert(all(abs(scales-1)<=0.02+1e-12,'all') && ...
        max(abs(diff(scales,1,2)),[],'all')<1e-12);
    assert(all(abs(d.command(1001,:)'-m.q0)<1e-12));
    assert(all(sign(diff(d.command(1000:1002,:)))==m.reversal_sign','all'));

    % Recover phase and amplitude independently from command samples at
    % one quarter and one half period. No physical output is inspected.
    phase = zeros(118,1);
    for k = 1:numel(a)
        j = a(k);
        y = (d.command(1001:end,j)-m.q0(j))*m.reversal_sign(j);
        quarter = round(250/m.freq(j));
        s = -0.5*y(1+2*quarter);
        c = y(1+quarter)+s;
        phase(k) = atan2(s,c);
        omega = 2*pi*m.freq(j);
        assert(abs(phase(k))<=0.60 && abs(omega*hypot(c,s)-m.speed(j))<1e-12);
        theta = omega*(0:5000)'/1000;
        assert(max(abs(y-(c*sin(theta)+s*(cos(theta)-1))))<1e-12);
    end
    assert(min(diff(sort(phase)))>1e-9,'Repeated sine phase.');
    fprintf('AS-007: 27 scenarios, 118 pairs, 236 traces, 6001 timestamps.\n');
    fprintf('Pairs by split: 48 train, 16 val, 54 test (16 ID, 38 high).\n');
    fprintf('Strong/weak requests: 67/51 pairs. Test checks: commands and metadata only.\n');
end
