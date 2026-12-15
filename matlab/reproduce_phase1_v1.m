% Run from repository root: run('matlab/reproduce_phase1_v1.m')
% MATLAB R2025b + Simulink. No hardware, training, or test-set scoring.
runSuite(fileparts(mfilename('fullpath')));

function runSuite(folder)
    start=tic;
    stages=["verify_design","verify_observe","verify_axis","check_nonlinear_simulink", ...
        "build_phase1","verify_phase1","extra_probes","check_pair_controls"];
    for name=stages
        fprintf('\n--- %s ---\n',name);
        run(fullfile(folder,name+".m"));
    end
    % Test the delivered SLX separately, including its embedded waveform.
    model='ActuatorScope_AK60';
    assert(~bdIsLoaded(model),'Please save and close the demo model before full verification.');
    load_system(fullfile(folder,[model '.slx']));
    guard=onCleanup(@() close_system(model,0));
    t=(0:360)'/1000;
    r=zeros(size(t));
    r(21:35)=0.19;
    r(36:49)=0.18;
    r(50:end)=-.055+.02*sin(2*pi*(t(50:end)-t(50)));
    output=sim(model);
    z=output.axisSignals;
    assert(isequal(size(z),[2881 15]));
    assert(max(abs(output.tout(1:8:end)-t))<1e-12);
    y=ascope.rollout(ascope.parameters(),r,1,0);
    columns=["i","a","v","q","w","bristle","temp","integ","applied","raw","u", ...
        "tau","fric","voltage","demand"];
    err=zeros(1,numel(columns));
    for j=1:numel(columns)
        err(j)=max(abs(z(1:8:end,j)-y.(columns(j))));
    end
    assert(max(err)<1e-10);
    fprintf('PASS 8 stages + standalone SLX. Maximum numeric difference %.4g, %.1f s.\n', ...
        max(err),toc(start));
end
