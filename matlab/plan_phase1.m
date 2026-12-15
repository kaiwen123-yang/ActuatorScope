% Phase 1 simulation plan only. Each pair reserves two complete A/B traces.
% Run from the repository root with run('matlab/plan_phase1.m').
planScenarios(fileparts(fileparts(mfilename('fullpath'))));

function planScenarios(root)
    % Order by load, speed, then frequency. All values refer to the request.
    [f,v,j] = ndgrid([0.5 1 2],[0.25 0.5 0.75],[0.5 1 1.5]);
    params = [j(:) v(:) f(:)];
    n = size(params,1);
    assert(n==27 && size(unique(params,'rows'),1)==27);
    omega = 2*pi*f(:);
    amplitude = v(:)./omega;
    acceleration = omega.*v(:);
    assert(all(abs(omega.*amplitude-v(:))<1e-12));
    assert(all(abs(omega.^2.*amplitude-acceleration)<1e-12));

    % Class codes use bits 1, 2, 4 for high load, speed, frequency.
    high = params == [1.5 0.75 2];
    code = high*[1;2;4];
    names = ["ID"; "high_load"; "high_speed"; "high_load_speed"; ...
        "high_frequency"; "high_load_frequency"; "high_speed_frequency"; ...
        "high_load_speed_frequency"];
    counts = accumarray(code+1,1,[8 1]);
    assert(isequal(counts,[8;4;4;2;4;2;2;1]));
    groups = accumarray(sum(high,2)+1,1,[4 1]);
    assert(isequal(groups,[8;12;6;1]));

    % Split entire pairs. High levels are held out from fitting and tuning.
    inDomain = code==0;
    pairs = [6*inDomain 2*inDomain 2*ones(n,1)];
    trajectories = 2*sum(pairs,2);
    assert(all(pairs(~inDomain,1:2)==0,'all') && all(pairs(:,3)==2));
    assert(isequal(sum(pairs,1),[48 16 54]) && sum(trajectories)==236);

    scenarios = table(compose("S%03d",(1:n)'),j(:),v(:),f(:),amplitude, ...
        acceleration,names(code+1),pairs(:,1),pairs(:,2),pairs(:,3), ...
        trajectories,repmat("planned",n,1),'VariableNames', ...
        {'scenario_id','J_load_over_J_ref','peak_speed_rad_s','frequency_Hz', ...
        'amplitude_rad','peak_acceleration_rad_s2','test_subset', ...
        'train_pairs','val_pairs','test_pairs','total_trajectories','status'});
    folder = fullfile(root,'experiments','phase1');
    if ~isfolder(folder)
        mkdir(folder);
    end
    writetable(scenarios,fullfile(folder,'scenarios.csv'));
    fprintf('Planned scenarios %d. ID, single, double, triple high: %d/%d/%d/%d.\n',n,groups);
    fprintf('Train/val/test pairs: %d/%d/%d. Planned trajectories: %d.\n', ...
        sum(pairs,1),sum(trajectories));
end
