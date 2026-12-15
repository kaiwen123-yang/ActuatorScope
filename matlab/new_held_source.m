% AS-010Z. Execute the sampled, held requests on the original virtual plant.
% Run from repository root: run('matlab/new_held_source.m')
heldSource(fileparts(fileparts(mfilename('fullpath'))));

function heldSource(root)
    folder=fullfile(root,'local','new_conditions');
    out=fullfile(root,'results');
    original=readtable(fullfile(out,'new_conditions_manifest.csv'),'TextType','string');
    baseline=readtable(fullfile(out,'new_conditions_branches.csv'),'TextType','string');
    splits=["cal","confirm"]; rows=cell(2,1);
    % The new execution holds the original single-precision requests at
    % 0,17,...,187 ms; no sampling of the response or historical commands.
    indices=1+17*floor((0:199)'/17);
    assert(isequal(unique(indices),(1:17:188)'));
    for f=1:2
        split=splits(f);
        m=original(original.split==split,:);
        old=baseline(baseline.split==split,:);
        s=load(fullfile(folder,split+"_inputs.mat"),'past','stress','plan');
        assert(height(m)==192*f && isequal(m.local_column,(1:height(m))'));
        assert(isequal(ascope.wavehash(s.past),m.past_sha256));
        assert(isequal(ascope.wavehash(s.stress),m.stress_sha256));
        assert(isequal(ascope.wavehash(permute(s.plan,[1 3 2])),m.plan_sha256));
        [id,bi,si,qi]=ascope.new_domain(split,"id",24*f,8100000+10000*f,17);
        [ood,bo,so,qo]=ascope.new_domain(split,"ood",24*f,8200000+10000*f,17);
        history=[id;ood]; b=[bi;bo];
        assert(isequal(history.trace_id,m.trace_id) && isequal(history.command_sha256,m.command_sha256));
        assert(isequal(cat(3,si.past,so.past),s.past) && isequal(cat(3,si.stress,so.stress),s.stress));
        plan=cat(2,si.plan,so.plan); q=cat(2,qi,qo);
        assert(isequal(plan,s.plan(indices,:,:)) && isequal(size(q),size(plan)));
        assert(isequal(b.parent_id,old.parent_id) && isequal(b.index,old.index));
        assert(isequal(b.shared_ms,min(200,17*ceil(old.shared_ms/17))));
        assert(all(b.unchanged_ms==min(200,b.shared_ms+1)));
        assert(all(b.shared_ms(b.index>1)<199));
        rows{f}=b(:,["split","parent_id","domain","index","branch","shared_ms","unchanged_ms"]);
        % One plan and four responses per parent and branch, matching the
        % AS-010D ordering: rest A/B followed by moving A/B.
        one=permute(plan(:,1:4:end,:),[1 3 2]);
        four=permute(reshape(q,200,4,[],9),[1 2 4 3]);
        rows{f}.plan_sha256=ascope.wavehash(reshape(one,200,1,[]));
        rows{f}.q_sha256=ascope.wavehash(reshape(four,200,4,[]));
        file=fullfile(folder,split+"_held.mat");
        if ~isfile(file)
            save(file,'plan','q','-v7');
        end
        cache=load(file);
        assert(numel(fieldnames(cache))==2 && isequal(cache.plan,plan) && isequal(cache.q,q));
        fprintf('%s: %d original histories and %d held command executions.\n', ...
            split,height(m),height(m)*9);
    end
    report=vertcat(rows{:});
    assert(height(report)==1296 && numel(unique(report.plan_sha256))==1296);
    path=fullfile(out,'new_held_source.csv');
    if isfile(path)
        assert(isequal(report,readtable(path,'TextType','string','VariableNamingRule','preserve')));
    else
        writetable(report,path);
    end
    fprintf('AS-010Z PASS. 576 repeated histories, 5184 held executions.\n');
end
