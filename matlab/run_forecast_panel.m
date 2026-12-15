function run_forecast_panel(replay)
% From the repository root: addpath('matlab'); run_forecast_panel(false)
% true verifies local models; false retrains the full development panel.
arguments
    replay (1,1) logical = false
end
root=fileparts(fileparts(mfilename('fullpath')));
n=0;
for domain=["ideal","sampled"]
    for h=[10 50]
        for kind=["Direct","Linear","Features","Kernel","MLP","TCN","GRU","Attn"]
            seeds=0;
            if ismember(kind,["MLP","TCN","GRU","Attn"])
                seeds=5101:5103;
            end
            for s=seeds
                forecast_trial(kind,s,domain,h,replay);
                n=n+1;
            end
        end
    end
end
assert(n==64);
fprintf('PASS: %d runs, replay=%d.\n',n,replay);
run(fullfile(root,'matlab','score_forecasts.m'));
end
