function run_development_v2(mode)
% From the repository root:
% addpath('matlab'); run_development_v2("replay")
% With no forecast cache, use "train" to rebuild the 64 settings.
arguments
    mode (1,1) string {mustBeMember(mode,["replay","train"])} = "replay"
end
folder=fileparts(mfilename('fullpath'));
base=fullfile(fileparts(folder),'data','raw','ak60_v1');
for fold=["train","val"]
    for name=["signals.mat","truth.mat"]
        assert(isfile(fullfile(base,fold,name)), ...
            'First provide v1 development folds according to the dataset guide.');
    end
end
start=tic;
stages=["verify_current_loop","verify_jitter_design","build_jitter","verify_jitter", ...
    "fit_graybox_v1","transfer_graybox","isolate_loop_effect","select_physics","outside_catalog"];
for name=stages
    run(fullfile(folder,name+".m"));
end
run_forecast_panel(mode=="replay");
for name=["summarize_forecasts","check_kernel_residual","check_fresh"]
    run(fullfile(folder,name+".m"));
end
fprintf('AS development v2 PASSED: %s, %.2f seconds.\n',mode,toc(start));
end
