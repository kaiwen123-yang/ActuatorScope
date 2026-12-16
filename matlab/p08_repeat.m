% AS-P08N. New matched simulated parents, different limits, same seven actions.
% Run from repository root: run('matlab/p08_repeat.m')
p08repeat(fileparts(fileparts(mfilename('fullpath'))));

function p08repeat(root)
    out=fullfile(root,'results');
    folder=fullfile(root,'local','p08');
    names=["base","limit80"];
    [m,probe]=p08_generate(root,names,881221,"repeat","N08_","n_","p08_repeat.csv");
    assert(height(m)==256 && numel(unique(m.parent_id))==64);
    assert(isequal(m.local_column,(1:256)') && isequal(m.member,repmat(["A";"B"],128,1)));
    assert(isequal(m.parent_id,repmat(repelem(compose("N08_%03d",(1:64)'),2),2,1)));
    assert(isequal(m.firmware,repelem(names',128)));
    assert(isequal(m.limit_Nm,repelem([2.78;2.31],128)) && all(m.delay_ms==1));
    assert(all(m.seed>911221 & m.seed<=915221) && all(m.obs_seed==m.seed+500000));
    for key=["parent_id","member","seed","obs_seed","command_sha256","reference_sha256","plans_sha256"]
        assert(isequal(m.(key)(1:128),m.(key)(129:256)));
    end
    x=load(fullfile(folder,'n_inputs.mat'));
    envelope=repelem([.5;1;.5;zeros(9,1)],17);
    delta=double(x.plans)-double(x.plans(:,1,:));
    target=(envelope(1:200)*[0 1 -1 3 -3 5 -5]).*reshape(m.pulse_rad,1,1,[]);
    assert(max(abs(target-delta),[],'all')<5e-8);
    % Check calibration indices using the issued commands before scoring.
    assert(isa(probe,'single') && isequal(size(probe),[205 6 4 256]));
    assert(all(isfinite(probe),'all') && all(probe(:,4,:,:)>=0,'all'));
    assert(isequal(probe(:,4:5,:,1:128),probe(:,4:5,:,129:end)));
    assert(isequal(probe(1:120,1,1,:),reshape(x.past(81:end,1,:),120,1,1,256)));
    assert(isequal(reshape(probe(121:205,1,:,:),85,4,256),x.plans(1:85,[1 2 4 6],:)));
    rows=m(:,["local_column","parent_id","member","firmware","trace_id","seed"]);
    rows.obs_seed=m.obs_seed+2000000;
    newSeeds=unique([m.seed;m.obs_seed;rows.obs_seed]);
    assert(numel(newSeeds)==192);
    for name=["continuous_manifest","new_conditions_manifest","transfer_manifest", ...
              "factorial_manifest","mismatch_manifest","orth_manifest","p07_manifest", ...
              "p08_source","p08_challenge","p08_combinations","p08_hidden","p08_observation"]
        old=readtable(fullfile(out,name+".csv"),'TextType','string','VariableNamingRule','preserve');
        assert(isempty(intersect(newSeeds,[old.seed;old.obs_seed])));
        for key=["parent_id","command_sha256","reference_sha256","plans_sha256"]
            if ismember(key,string(old.Properties.VariableNames))
                assert(isempty(intersect(m.(key),old.(key))));
            end
        end
    end
    rows.probe_sha256=ascope.wavehash(reshape(probe,205,24,256));
    path=fullfile(folder,"n_observations.mat");
    if ~isfile(path), save(path,'probe','-v7'); end
    data=load(path);
    assert(isscalar(fieldnames(data)) && isequal(data.probe,probe));
    file=fullfile(out,"p08_repeat_obs.csv");
    if ~isfile(file), writetable(rows,file); end
    old=readtable(file,'TextType','string','VariableNamingRule','preserve');
    assert(isequal(rows,old));
    fprintf('AS-P08N PASS: 64 new parents, 256 histories, 1792 branches, 1024 probe trials.\n');
end
