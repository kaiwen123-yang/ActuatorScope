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

    m=p08_generate(root,names,881216,"hidden","P08_","h_","p08_hidden.csv");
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
end
