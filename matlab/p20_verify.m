function p20_verify(out)
%P20_VERIFY Check the released summary files, without the large MAT dataset.
arguments
    out (1,1) string = fullfile(fileparts(mfilename("fullpath")),"..","results")
end
file=@(n) fullfile(out,"p20_"+n+".csv");
read=@(n) readtable(file(n),"TextType","string");
s=read("summary"); p=read("parents"); m=read("convergence");
f=read("refine"); z=read("interactions"); a=read("envelope");
t=read("tests"); u=read("pwm"); e=read("stress");
assert(height(p)==2048 && height(s)==40 && height(z)==256 && height(m)==64)
assert(isequal(sort(z.parent),(0:255)') && all(isfinite(z{:,:}),"all"))
names=["L0" "L1" "L2" "L3a" "L3b" "L4a" "L4b" "L4c"];
for name=names
    sub=p(p.model==name,:);
    assert(isequal(sort(sub.parent),(0:255)') && all(sub.task==mod(sub.parent,4)+1))
    assert(isequal(sort(m.first(m.model==name)),(0:32:224)'))
    for task=0:4
        v=s(s.model==name & s.task==task,:);
        x=sub(sub.task==task | task==0,:);
        assert(height(v)==1 && height(x)==v.parents && v.branches==height(x)*56)
        assert(v.histories==height(x)*8 && sum(x.changed)==v.changed && sum(x.costly_1)==v.costly_1)
        assert(abs(median(x.dq_mrad)-v.dq_median_mrad)<1e-9)
        assert(abs(median(x.diq_A)-v.di_median_A)<1e-9)
        assert(abs(median(x.dtau_Nm)-v.dtau_median_Nm)<1e-9)
        assert(abs(mean(x.regret_mrad)-v.mean_regret_mrad)<1e-9 && v.max_impulse_error_Nms<1e-9)
        if startsWith(name,"L4")
            assert(sum(x.limited)==v.voltage_limited && v.max_energy_error_J<1e-5)
            assert(v.peak_voltage_V<=p20_config(name).bus/sqrt(3)+1e-8)
        end
    end
    y=a(a.model==name,:);
    assert(y.branches==14336 && y.over9<=y.over3 && y.over640<=y.over490)
    assert(y.over490<=y.over320 && y.over320<=y.over233)
    assert(y.voltage_clipped==sum(sub.limited) || (~startsWith(name,"L4") && isnan(y.voltage_clipped)))
end
assert(sum(s.branches(s.task==0))==114688 && all(m.costly_switches==0))
assert(all(m.p19_q_rad(m.model=="L2")<2e-8) && all(m.p19_iq_A(m.model=="L2")<2e-8))
assert(all(m.p19_shaft_Nm(m.model=="L2")<2e-8))
assert(sum(f.flag)==sum(m.flags) && all(f.pick64==f.pick128))
assert(all(f.q64_128_mrad<=.1 & f.i64_128_A<=.01 & f.shaft64_128_Nm<=.01))
assert(height(t)==8 && all(t.result=="PASS"))
assert(height(u)==15 && all(u.numerics_ok==1) && max(u.balance_error_W)<1e-4)
assert(height(e)==11 && all(e.branches==1792) && all(e.max_energy_J<1e-5))
assert(e.mean_q_mrad(e.label=="match")==0 && e.mean_iq_A(e.label=="load_pulse")>0)
loop=read("pwm_loop");
assert(height(loop)==24 && all(loop.balance_J<1e-5) && max(loop.volt_second_error_V)<1e-10)
assert(all(loop.voltage_limit_periods(loop.profile<=3)==0))
assert(nnz(loop.voltage_limit_periods)==4 && all(loop.dq_mrad(loop.profile==0)==0))
assert(max(loop.refine_q_mrad)<.001 && max(loop.refine_iq_A)<.0001 && ...
    max(loop.refine_shaft_Nm)<.0001)
fprintf('PASS: 24 closed-loop switching checks.\n')
fprintf('PASS: %d configurations x 14336 branches x 2 resolutions, %d flagged, %d PWM probes.\n', ...
    numel(names),sum(m.flags),height(u))
end
