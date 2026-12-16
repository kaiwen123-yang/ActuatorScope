% AS-P08X. Previously unused parent set and three combinations of servo changes.
% From the repository root: run('matlab/p08_combinations.m')
p08combinations(fileparts(fileparts(mfilename('fullpath'))));

function p08combinations(root)
    names=["x_low","x_high","x_out"];
    m=p08_generate(root,names,881218,"combinations","X08_","x_","p08_combinations.csv");
    assert(height(m)==384 && numel(unique(m.parent_id))==64);
    assert(isequal(m.local_column,(1:384)'));
    assert(isequal(m.firmware,repelem(names',128)));
    assert(isequal(m.member,repmat(["A";"B"],192,1)));
    assert(isequal(m.parent_id,repmat(repelem(compose("X08_%03d",(1:64)'),2),3,1)));
    assert(isequal(m.delay_ms,repelem([3;2;3],128)));
    assert(isequal(m.kp,repelem([22.8;33;30],128)));
    assert(isequal(m.limit_Nm,repelem([2.35;2.48;2.62],128)));
    assert(isequal(m.integrator,repelem(["conditional";"backcalc";"backcalc"],128)));
    assert(isequal(m.aw,repelem([18;18;6],128)));
    assert(isequal(m.friction,repelem(["bristle";"bristle";"stribeck"],128)));
    assert(all(m.seed>901218 & m.seed<=905218));
    for key=["parent_id","member","seed","obs_seed","command_sha256","reference_sha256","plans_sha256"]
        assert(isequal(m.(key)(1:128),m.(key)(129:256),m.(key)(257:384)));
    end
    fprintf('AS-P08X PASS: 64 parents x 3 settings x 2 members x 5 commands.\n');
end
