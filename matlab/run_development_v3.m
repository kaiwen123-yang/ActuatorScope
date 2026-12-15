function run_development_v3(mode)
% MATLAB R2025b + Deep Learning Toolbox. No GPU probe, v1 test, or hardware.
% addpath('matlab'); run_development_v3("replay") % cached CPU networks
% addpath('matlab'); run_development_v3("train")  % retrain locally
arguments
    mode (1,1) string {mustBeMember(mode,["replay","train"])} = "replay"
end
folder=fileparts(mfilename('fullpath'));
root=fileparts(folder);
assert(isfile(fullfile(root,'results','graybox_v1_frozen.csv')));
if mode=="replay"
    for seed=9201:9203
        for h=[50 200]
            for i=0:1
                file=fullfile(root,'local','ms_v3',"ms_"+h+"_"+i+"_"+seed+".mat");
                assert(isfile(file),'No cached v3 model. Use train on first checkout.');
            end
        end
    end
end
t=tic;
for item=["build_continuous","verify_continuous","assess_current_features", ...
        "current_robust","identify_continuous","motion_reset","joint_warm_start"]
    run(fullfile(folder,item+".m"));
end
for seed=9201:9203
    for h=[50 200]
        for i=[false true]
            multiscale_trial(h,i,seed,mode=="replay");
        end
    end
end
run(fullfile(folder,'score_multiscale.m'));
run(fullfile(folder,'compare_continuous.m'));
fprintf('AS-009 development v3 PASS (%s), elapsed %.2f s\n',mode,toc(t));
end
