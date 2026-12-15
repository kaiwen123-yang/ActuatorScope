% AS-010D. New simulated development calibration and confirmation parents.
% From repository root: run('matlab/new_conditions.m')
newConditions(fileparts(fileparts(mfilename('fullpath'))));

function newConditions(root)
    started=tic;
    folder=fullfile(root,'local','new_conditions');
    if ~isfolder(folder), mkdir(folder); end
    out=fullfile(root,'results');
    previous=readtable(fullfile(out,'continuous_manifest.csv'),'TextType','string');
    history=cell(2,1); probes=cell(2,1);
    splits=["cal","confirm"];
    for f=1:2
        split=splits(f);
        [id,idBranches,idInput,idQ]=ascope.new_domain(split,"id",24*f,8100000+10000*f,1);
        [ood,oodBranches,oodInput,oodQ]=ascope.new_domain(split,"ood",24*f,8200000+10000*f,1);
        h=[id;ood]; branches=[idBranches;oodBranches];
        n=height(h); h.local_column=(1:n)';
        past=cat(3,idInput.past,oodInput.past);
        stress=cat(3,idInput.stress,oodInput.stress);
        plan=cat(2,idInput.plan,oodInput.plan);
        q=cat(2,idQ,oodQ);
        assert(n==192*f && isequal(size(q),size(plan),[200 n 9]));
        assert(isequal(size(past),size(stress),[200 8 n]));
        assert(isequal(past(:,1,:),stress(:,1,:)));
        assert(isequal(h.member,repmat(["A";"B";"A";"B"],n/4,1)));
        assert(isequal(h.moving,repmat([false;false;true;true],n/4,1)));
        assert(isequal(h.parent_id,repelem(h.parent_id(1:4:end),4)));
        assert(isequal(h.pair_id(1:2:end),h.pair_id(2:2:end)));
        for i=1:4
            assert(isequal(plan(:,i:4:end,:),plan(:,1:4:end,:)));
        end
        validateClock(past);
        validateClock(stress);
        h.past_sha256=ascope.wavehash(past);
        h.stress_sha256=ascope.wavehash(stress);
        h.base_plan_sha256=ascope.wavehash(reshape(plan(:,:,1),200,1,n));
        h.plan_sha256=ascope.wavehash(permute(plan,[1 3 2]));
        h.q_sha256=ascope.wavehash(permute(q,[1 3 2]));
        canonical=permute(plan(:,1:4:end,:),[1 3 2]);
        branches.plan_sha256=ascope.wavehash(reshape(canonical,200,1,[]));
        assert(isequal(branches.parent_id,repelem(h.parent_id(1:4:end),9)));
        assert(isequal(branches.plan_sha256(1:9:end),h.base_plan_sha256(1:4:end)));
        inputs=fullfile(folder,split+"_inputs.mat");
        labels=fullfile(folder,split+"_labels.mat");
        if ~isfile(inputs) && ~isfile(labels)
            save(inputs,'past','stress','plan','-v7');
            save(labels,'q','-v7');
        end
        x=load(inputs); y=load(labels);
        assert(numel(fieldnames(x))==3 && isscalar(fieldnames(y)));
        assert(isequal(x.past,past) && isequal(x.stress,stress) && ...
            isequal(x.plan,plan) && isequal(y.q,q),'Cache mismatch. Preserve the old version.');
        history{f}=h; probes{f}=branches;
        fprintf('%s: %d parents, %d histories, %d plans per history, %.1f s\n', ...
            split,n/4,n,size(q,3),toc(started));
    end
    h=vertcat(history{:}); branches=vertcat(probes{:});
    assert(height(h)==576 && height(branches)==1296);
    for key=["parent_id","seed","obs_seed","plan_sha256","base_plan_sha256"]
        assert(numel(unique(h.(key)))==144);
    end
    for key=["trace_id","command_sha256","past_sha256","stress_sha256"]
        assert(numel(unique(h.(key)))==576);
    end
    assert(numel(unique(h.pair_id))==288 && numel(unique(branches.plan_sha256))==1296);
    for key=["parent_id","pair_id","trace_id","command_sha256","past_sha256","stress_sha256"]
        assert(isempty(intersect(h.(key),previous.(key))));
    end
    assert(numel(unique([h.seed;h.obs_seed]))==288);
    assert(isempty(intersect([h.seed;h.obs_seed],[previous.seed;previous.obs_seed])));
    assert(isempty(intersect(branches.plan_sha256,previous.plan_sha256)));
    publishOrVerify(h,fullfile(out,'new_conditions_manifest.csv'));
    publishOrVerify(branches,fullfile(out,'new_conditions_branches.csv'));
    fprintf('AS-010D PASS. 144 parents, 576 histories, 5184 responses, %.1f s.\n',toc(started));
end

function publishOrVerify(t,path)
    if isfile(path)
        x=readtable(path,'TextType','string','VariableNamingRule','preserve');
        assert(isequal(t.Properties.VariableNames,x.Properties.VariableNames));
        for key=string(t.Properties.VariableNames)
            if isstring(t.(key))
                assert(isequal(t.(key),x.(key)));
            else
                assert(all(abs(double(t.(key))-double(x.(key)))<1e-9));
            end
        end
    else
        writetable(t,path);
    end
end

function validateClock(data)
    stamp=double(squeeze(data(:,8,:))); age=double(squeeze(data(:,4,:)));
    assert(all(diff(stamp)>=0,'all') && all(age>=0,'all'));
    assert(max(abs(stamp+age-(400:599)'*.001),[],'all')<1e-6);
    assert(isequal(logical(squeeze(data(2:end,5,:))),diff(stamp)==0));
end
