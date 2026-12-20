function c = p20_config(name,steps)
%P20_CONFIG Offline single-joint hypotheses. These are not device settings.
arguments
    name (1,1) string
    steps (1,1) double = 16
end
assert(ismember(name,["L0","L1","L2","L3a","L3b","L4a","L4b","L4c"]))
assert(ismember(steps,[16 32 64 128]))
c.name=name;
c.steps=steps;                       % RK4 substeps / ms; PI always at 16 kHz
c.order=2;
if name=="L0"
    c.order=1;
elseif ismember(name,["L3a","L3b","L4c"])
    c.order=3;
end
c.fraction=0;
if c.order==3
    c.fraction=.30;
    if name=="L3a"
        c.fraction=.10;
    end
end
c.nonlinear=~ismember(name,["L0","L1"]);
c.foc=startsWith(name,"L4");
c.bus=24+24*(name=="L4b");
c.J=.0008766;                       % total reflected drive-side inertia
c.N=6;
c.poles=14;                         % pole pairs
c.kt=.5994;                         % effective output-coordinate coefficient
c.R=.2975;
c.Ld=.000338;
c.Lq=.000338;
c.psi=c.kt/(1.5*c.poles*c.N);       % conditional flux mapping, ideal gearbox
c.currentLimit=6;                   % assumed peak dq reference, not bus ADC
c.piRate=16000;
c.Rscale=1;
c.Lscale=1;
c.fluxScale=1;
c.feedforward=1;
c.tempCoeff=.0039;
c.initialRise=0;
end
