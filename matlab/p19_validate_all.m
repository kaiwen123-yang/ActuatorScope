function result = p19_validate_all(root,output)
%P19_VALIDATE_ALL Cross-check all generated MAT shards without network access.
arguments
    root (1,1) string
    output (1,1) string = ""
end
splits = ["train","dev","stress_ref","stress"];
counts = [1024,256,256,256];
seeds = [19122001,19122002,19122003,19122003];
rows = cell(56,1);
next = 0;
for j=1:numel(splits)
    for offset=0:32:counts(j)-1
        folder = fullfile(root,splits(j),sprintf('%04d',offset));
        assert(isfile(fullfile(folder,"done.json")))
        receipt = jsondecode(fileread(fullfile(folder,"done.json")));
        assert(receipt.identity.first == offset && receipt.identity.seed == seeds(j))
        [x,key] = p19_inputs(folder);
        if isfield(receipt.identity,"steps")
            assert((x.feedback_step>0)==receipt.identity.digital)
        end
        assert(isequal(size(x.rx),[256 240 8]))
        assert(all(key(:,1)==seeds(j)) && isequal(double(key(:,2)),repelem((offset:offset+31)',8)))
        r = p19_bench_check(folder,true);
        row = struct("split",splits(j),"first",offset,"histories",r.histories, ...
            "trajectories",r.trajectories,"max_cut",r.max_cut_abs, ...
            "max_terminal",r.max_terminal_abs,"max_history",r.max_history_abs, ...
            "max_future",r.max_future_abs,"max_angle_rad",r.future.q_post, ...
            "max_iq_A",r.future.iq_pre,"max_shaft_Nm",r.future.shaft_pre, ...
            "max_speed_rad_s",r.future.w_post,"max_rmse_diff_rad",r.max_rmse_diff_rad, ...
            "passed",double(r.passed),"failed_branches",r.failed_branches, ...
            "row",r.row,"branch",r.branch,"raw_changed",r.raw_changed,"changed",r.changed,"max_regret_rad",r.max_regret_rad);
        next = next+1;
        rows{next} = row;
    end
end
result = struct2table(vertcat(rows{:}));
assert(height(result)==56 && sum(result.trajectories)==100352 && sum(result.changed)==0)
if strlength(output)>0
    writetable(result,output)
end
assert(all(result.passed==1),'See failed shards in diagnostic CSV.')
end
