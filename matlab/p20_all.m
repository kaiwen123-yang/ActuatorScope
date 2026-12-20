function result = p20_all(root,work,out)
%P20_ALL Run only the MATLAB simulated single-axis tests. No hardware.
% From repository root, addpath('matlab'); p20_all(root,work,out)
% root is the P19-RK4-64-v1 release. work holds resumable MAT shards.
arguments
    root (1,1) string
    work (1,1) string
    out (1,1) string
end
assert(isfolder(fullfile(root,"dev")))
if ~isfolder(out)
    mkdir(out)
end
p20_run(root,work)
names=["L0" "L1" "L2" "L3a" "L3b" "L4a" "L4b" "L4c"];
p20_run(root,work,0:32:224,names,64)
writetable(p20_test(),fullfile(out,"p20_tests.csv"))
pwm=p20_pwm_probe();
assert(all(pwm.numerics_ok))
writetable(pwm,fullfile(out,"p20_pwm.csv"))
writetable(p20_pwm_loop(),fullfile(out,"p20_pwm_loop.csv"))
result=p20_report(root,work,out);
writetable(p20_refine(root,work),fullfile(out,"p20_refine.csv"))
writetable(p20_stress(root,work),fullfile(out,"p20_stress.csv"))
writetable(p20_envelope(work),fullfile(out,"p20_envelope.csv"))
[~,example,f]=p20_demo(fullfile(out,"p20_demo.png"));
writetable(example,fullfile(out,"p20_demo.csv"))
close(f)
p20_verify(out)
end
