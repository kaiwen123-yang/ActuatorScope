% AS-010T. Regenerate training labels for the 17 ms command clock.
% Also produce an independent transfer fold, without scoring any model.
heldTraining(fileparts(fileparts(mfilename('fullpath'))));

function heldTraining(root)
    folder=fullfile(root,'local','new_conditions');
    if ~isfolder(folder), mkdir(folder); end
    out=fullfile(root,'results');
    sample=1+17*floor((0:199)'/17);
    training(root,folder,out,sample);
    transfer(folder,out,sample);
    fprintf('AS-010T sources PASS. 3840 training responses and 3456 transfer responses.\n');
end

function training(root,folder,out,sample)
    saved=readtable(fullfile(out,'branch_manifest.csv'),'TextType','string');
    saved=saved(saved.split=="train",:);
    assert(isequal(saved.index,(1:5)') && all(saved.traces==768));
    original=load(fullfile(root,'local','branches','train.mat'),'plan','q','isense');
    for name=["plan","q","isense"]
        assert(isequal(ascope.wavehash(original.(name)),saved.(name+"_sha256")));
    end
    [u,m]=ascope.replay_inputs(root,"train");
    assert(height(m)==768 && numel(unique(m.parent_id))==192);
    x=load(fullfile(root,'data','raw','continuous_v3','train','signals.mat'));
    assert(isequal(ascope.wavehash(x.past),m.past_sha256));
    assert(isequal(ascope.wavehash(x.stress),m.stress_sha256));
    assert(isequal(x.plan,original.plan(:,:,1),single(u(601:800,:))));
    assert(isequal(reshape(x.past(:,1,:),200,768),reshape(x.stress(:,1,:),200,768), ...
        single(u(401:600,:))));
    p=ascope.parameters(); p.sub=16; p.inner=struct('hz',m.hz);
    assert(p.Ts==.001 && p.delay==1);
    source=ascope.current_loop(p,u,m.ratio,m.q0);
    assert(isequal(single(source.q(602:801,:)),original.q(:,:,1)));
    assert(isequal(single(source.iSense(602:801,:)),original.isense(:,:,1)));
    target=single(permute(cat(3,source.q(602:801,:),source.w(602:801,:), ...
        source.tau(602:801,:)),[1 3 2]));
    assert(isequal(ascope.wavehash(target),m.truth_sha256));
    plan=original.plan(sample,:,:);
    q=zeros(size(plan),'single');
    report=saved(:,["split","index","branch","parents","traces","shared_ms","unchanged_ms"]);
    report.shared_ms=min(200,17*ceil(saved.shared_ms/17));
    report.unchanged_ms=min(200,report.shared_ms+1);
    assert(isequal(report.unchanged_ms,[200;18;18;103;103]));
    for k=1:5
        c=u; c(601:800,:)=double(plan(:,:,k));
        y=ascope.current_loop(p,c,m.ratio,m.q0);
        assert(isequal(y.applied(601:800,:),c(600:799,:)));
        for field=["a","v","iSense","temp","q","w","tau"]
            assert(isequal(source.(field)(1:601,:),y.(field)(1:601,:)));
        end
        q(:,:,k)=single(y.q(602:801,:));
        if k==1
            ref=y.q(602:801,:);
        else
            b=report.shared_ms(k);
            assert(isequal(plan(1:b,:,k),plan(1:b,:,1)) && all(plan(b+1,:,k)~=plan(b+1,:,1)));
            assert(isequal(y.q(602:602+b,:),ref(1:b+1,:)));
            assert(all(any(q(:,:,k)~=q(:,:,1),1)));
        end
    end
    report.plan_sha256=ascope.wavehash(plan);
    report.q_sha256=ascope.wavehash(q);
    saveHeld(fullfile(folder,'train_held.mat'),plan,q);
    publish(report,fullfile(out,'held_training.csv'));
    fprintf('AS-010T training: %d histories on %d original parents.\n',height(m),numel(unique(m.parent_id)));
end

function transfer(folder,out,sample)
    % Obtain the original full-resolution task reference separately. Do
    % not retain its 1 ms response. Only the held response is a label.
    [h1,b1,x1]=ascope.new_domain("transfer","id",48,8130000,1);
    [h2,b2,x2]=ascope.new_domain("transfer","ood",48,8230000,1);
    [i,bi,si,qi]=ascope.new_domain("transfer","id",48,8130000,17);
    [o,bo,so,qo]=ascope.new_domain("transfer","ood",48,8230000,17);
    assert(isequal(h1,i) && isequal(h2,o));
    h=[i;o]; h.local_column=(1:384)';
    branches=[bi;bo]; raw=[b1;b2];
    assert(isequal(branches.parent_id,raw.parent_id,repelem(h.parent_id(1:4:end),9)));
    assert(isequal(branches.shared_ms,min(200,17*ceil(raw.shared_ms/17))));
    assert(isequal(branches.unchanged_ms,min(200,1+branches.shared_ms)));
    assert(all(branches.shared_ms(branches.index~=1)<199));
    past=cat(3,x1.past,x2.past); stress=cat(3,x1.stress,x2.stress);
    plan=cat(2,x1.plan,x2.plan); held=cat(2,si.plan,so.plan); q=cat(2,qi,qo);
    assert(isequal(size(past),size(stress),[200 8 384]));
    assert(isequal(size(plan),size(held),size(q),[200 384 9]));
    assert(isequal(past,cat(3,si.past,so.past)) && isequal(stress,cat(3,si.stress,so.stress)));
    assert(isequal(held,plan(sample,:,:)));
    for j=2:4
        assert(isequal(plan(:,1:4:end,:),plan(:,j:4:end,:)));
    end
    h.past_sha256=ascope.wavehash(past);
    h.stress_sha256=ascope.wavehash(stress);
    h.base_plan_sha256=ascope.wavehash(reshape(plan(:,:,1),200,1,[]));
    h.plan_sha256=ascope.wavehash(permute(plan,[1 3 2]));
    h.q_sha256=ascope.wavehash(permute(q,[1 3 2]));
    branches.raw_plan_sha256=ascope.wavehash(reshape(permute(plan(:,1:4:end,:),[1 3 2]),200,1,[]));
    branches.plan_sha256=ascope.wavehash(reshape(permute(held(:,1:4:end,:),[1 3 2]),200,1,[]));
    four=permute(reshape(q,200,4,[],9),[1 2 4 3]);
    branches.q_sha256=ascope.wavehash(reshape(four,200,4,[]));
    % Existing public manifests only. No calibration or confirmation MAT is opened.
    old=readtable(fullfile(out,'new_conditions_manifest.csv'),'TextType','string');
    v3=readtable(fullfile(out,'continuous_manifest.csv'),'TextType','string');
    earlier=readtable(fullfile(out,'new_conditions_branches.csv'),'TextType','string');
    heldEarlier=readtable(fullfile(out,'new_held_source.csv'),'TextType','string');
    assert(isequal(h.Properties.VariableNames,old.Properties.VariableNames));
    assert(numel(unique(h.parent_id))==96 && numel(unique(h.pair_id))==192);
    assert(numel(unique(h.trace_id))==384 && numel(unique([h.seed;h.obs_seed]))==192);
    for key=["parent_id","pair_id","trace_id","command_sha256","past_sha256","stress_sha256"]
        assert(isempty(intersect(h.(key),[old.(key);v3.(key)])));
    end
    assert(isempty(intersect([h.seed;h.obs_seed],[old.seed;old.obs_seed;v3.seed;v3.obs_seed])));
    newPlans=[branches.raw_plan_sha256;branches.plan_sha256];
    assert(numel(unique(newPlans))==1728);
    assert(isempty(intersect(newPlans,[earlier.plan_sha256;heldEarlier.plan_sha256;v3.plan_sha256])));
    path=fullfile(folder,'transfer_inputs.mat');
    if ~isfile(path)
        save(path,'past','stress','plan','-v7');
    end
    x=load(path);
    assert(numel(fieldnames(x))==3 && isequal(x.past,past) && ...
        isequal(x.stress,stress) && isequal(x.plan,plan));
    saveHeld(fullfile(folder,'transfer_held.mat'),held,q);
    publish(h,fullfile(out,'transfer_manifest.csv'));
    publish(branches,fullfile(out,'transfer_branches.csv'));
end

function saveHeld(file,plan,q)
    assert(isa(plan,'single') && isa(q,'single'));
    if ~isfile(file)
        save(file,'plan','q','-v7');
    end
    y=load(file);
    assert(numel(fieldnames(y))==2 && isequal(y.plan,plan) && isequal(y.q,q));
end

function publish(t,path)
    if ~isfile(path)
        writetable(t,path);
    end
    x=readtable(path,'TextType','string','VariableNamingRule','preserve');
    assert(isequal(t.Properties.VariableNames,x.Properties.VariableNames));
    for key=string(t.Properties.VariableNames)
        if isstring(t.(key))
            assert(isequal(t.(key),x.(key)));
        else
            assert(all(abs(double(t.(key))-double(x.(key)))<1e-9));
        end
    end
end
