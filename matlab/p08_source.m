% AS-P08S. Synthetic development set for fixed, unknown servo changes.
% From the repository root: run('matlab/p08_source.m')
p08source(fileparts(fileparts(mfilename('fullpath'))));

function p08source(root)
    one=["base","delay3","kp80","kp120","limit80","conditional"];
    a=p08_generate(root,one,881216,"development","P08_","","p08_source.csv");
    b=p08_generate(root,"combo",881217,"challenge","C08_","challenge_","p08_challenge.csv");
    assert(isempty(intersect([a.seed;a.obs_seed],[b.seed;b.obs_seed])));
    for key=["parent_id","command_sha256","reference_sha256","plans_sha256"]
        assert(isempty(intersect(a.(key),b.(key))));
    end
    fprintf('AS-P08S PASS: disjoint development and combined-shift parent sets.\n');
end
