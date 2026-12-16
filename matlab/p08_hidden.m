% AS-P08H. Fixed early pulses, two existing simulated torque limits.
% First run matlab/p08_source.m on a clean checkout. No hardware interface.
p08hidden(fileparts(fileparts(mfilename('fullpath'))));

function p08hidden(root)
    folder=fullfile(root,'local','p08');
    out=fullfile(root,'results');
    prior=readtable(fullfile(out,'p08_source.csv'),'TextType','string','VariableNamingRule','preserve');
    old=load(fullfile(folder,'inputs.mat'),'past','plans','ref');
    truth=load(fullfile(folder,'labels.mat'),'q');
    names=["base","limit80"];
    idx=find(ismember(prior.firmware,names));
    assert(isequal(idx,[1:128 513:640]'));
    a=prior(idx,:);
    assert(isequal(a.past_sha256,ascope.wavehash(old.past(:,:,idx))));
    assert(isequal(a.reference_sha256,ascope.wavehash(reshape(old.ref(:,idx),200,1,[]))));
    assert(isequal(a.plans_sha256,ascope.wavehash(old.plans(:,:,idx))));
    assert(isequal(a.q_sha256,ascope.wavehash(truth.q(:,:,idx))));

    [m,probe]=p08_generate(root,names,881216,"hidden","P08_","h_","p08_hidden.csv");
    assert(height(m)==256 && numel(unique(m.parent_id))==64);
    assert(isequal(m.local_column,(1:256)') && isequal(m.member,repmat(["A";"B"],128,1)));
    for key=["parent_id","member","firmware","trace_id","command_sha256","past_sha256", ...
             "reference_sha256","seed","obs_seed","strong","moving","delay_ms","integrator"]
        assert(isequal(m.(key),a.(key)));
    end
    for key=["parent_id","member","seed","obs_seed","command_sha256","reference_sha256","plans_sha256"]
        assert(isequal(m.(key)(1:128),m.(key)(129:256)));
    end
    assert(all(abs(a.limit_Nm-m.limit_Nm)<1e-12) && all(m.delay_ms==1));
    x=load(fullfile(folder,'h_inputs.mat'));
    y=load(fullfile(folder,'h_labels.mat'));
    assert(isequal(x.past,old.past(:,:,idx)) && isequal(x.ref,old.ref(:,idx)));
    assert(isequal(x.plans(:,1:3,:),old.plans(:,1:3,idx)));
    assert(isequal(y.q(:,1:3,:),truth.q(:,1:3,idx)));
    % Check the full planned intervention before any response comparison.
    envelope=repelem([.5;1;.5;zeros(9,1)],17);
    delta=double(x.plans)-double(x.plans(:,1,:));
    target=(envelope(1:200)*[0 1 -1 3 -3 5 -5]).*reshape(m.pulse_rad,1,1,[]);
    assert(max(abs(target-delta),[],'all')<5e-8);
    fprintf('AS-P08H PASS: 256 histories, 1792 branches, 768 original branches exact.\n');
    observation(folder,out,m,probe);
end

function observation(folder,out,m,probe)
    % AS-P08O. Independent observation streams for a separate reset trial.
    assert(isa(probe,'single') && isequal(size(probe),[205 6 4 256]));
    assert(all(isfinite(probe),'all') && all(probe(:,4,:,:)>=0,'all'));
    keys=["local_column","parent_id","member","firmware","trace_id","seed"];
    rows=m(:,keys);
    rows.obs_seed=m.obs_seed+2000000;
    assert(numel(unique(rows.obs_seed))==64);
    assert(isequal(rows.obs_seed,repmat(repelem(rows.obs_seed(1:2:128),2),2,1)));
    assert(isequal(probe(:,4:5,:,1:128),probe(:,4:5,:,129:end)));
    for name=["continuous_manifest","new_conditions_manifest","transfer_manifest", ...
              "factorial_manifest","mismatch_manifest","orth_manifest","p07_manifest", ...
              "p08_source","p08_challenge","p08_combinations","p08_hidden"]
        old=readtable(fullfile(out,name+".csv"),'TextType','string');
        assert(isempty(intersect(rows.obs_seed,[old.seed;old.obs_seed])));
    end
    rows.probe_sha256=ascope.wavehash(reshape(probe,205,24,256));
    path=fullfile(folder,"o_inputs.mat");
    if ~isfile(path), save(path,'probe','-v7'); end
    data=load(path);
    assert(isscalar(fieldnames(data)) && isequal(data.probe,probe));
    file=fullfile(out,"p08_observation.csv");
    if ~isfile(file), writetable(rows,file); end
    old=readtable(file,'TextType','string','VariableNamingRule','preserve');
    assert(isequal(old,rows));
    fprintf('AS-P08O PASS: 64 new noise seeds, 256 columns x 4 trials x 205 received slots.\n');
end
