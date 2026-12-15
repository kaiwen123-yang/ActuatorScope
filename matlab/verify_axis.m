% AS-006. Development-only numerical and mechanism checks, no test score.
auditVirtualAxis(fileparts(fileparts(mfilename('fullpath'))));

function auditVirtualAxis(root)
    p=ascope.parameters();
    % Both directions, two inertias. Four independent preload histories.
    req=zeros(750,4);
    req(121:128,:)=repmat([.37 .55 -.37 -.55],8,1);
    req(129:138,:)=repmat([.55 .55 -.55 -.55],10,1);
    req(139:end,:)=-.04*[ones(612,2) -ones(612,2)];
    J=[.5 .5 1 1]; q0=zeros(1,4);
    run=@(param)ascope.rollout(param,req,J,q0);
    ref=run(p);
    assert(isequal(ref,run(p)));
    assert(max(abs(ref.u),[],'all')<=p.uMax);
    assert(isequal(ref.applied(2:end,:),req(1:end-1,:)));
    assert(all(ref.q(1:122,:)==0,'all'));
    changed=req; changed(251:end,:)=-0.2;
    alt=ascope.rollout(p,changed,J,q0);
    assert(isequal(ref.q(1:251,:),alt.q(1:251,:)),'Future request affected prefix.');
    assert(all(abs(ref.raw(123:138,:))>p.uMax,'all'));
    same = @(v) max(abs(v(129:139,1:2:end)-v(129:139,2:2:end)),[],'all');
    assert(same(ref.a)<1e-12 && same(ref.i)<1e-12 && same(ref.q)<1e-12);
    % If the integral is removed the same clipped preloads must coincide.
    p0=p; p0.controller="none"; noInt=run(p0);
    assert(pairGap(noInt.q)<1e-12 && pairGap(ref.q)>1e-5);
    % Rigid, frictionless balance and static equilibrium.
    p0=p; p0.elastic=false; p0.friction="off";
    rigid=run(p0);
    assert(isequal(rigid.q,rigid.a) && isequal(rigid.w,rigid.v));
    assert(max(abs(rigid.tau-rigid.i.*(p.K*J*p.Jref./(p.Ja+J*p.Jref))),[],'all')<1e-12);
    p0=p; p0.sub=4; coarse=run(p0);
    p0.sub=16; fine=run(p0);
    fields=["q","w","i","tau"]; scale=[1 20 5 5];
    convergence=zeros(4,2);
    for k=1:4
        field=fields(k);
        convergence(k,:)=[rmsGap(coarse.(field),ref.(field)), ...
            rmsGap(ref.(field),fine.(field))]/scale(k);
    end
    crossing=@(y)firstCross(y.w);
    r=[crossing(coarse);crossing(ref);crossing(fine)];
    assert(max(max(r)-min(r))<=1 && max(convergence,[],'all')<1e-3);
    assert(max(convergence(:,2))<max(convergence(:,1)));
    % Unit tests on the equation: ensure each intervention has an effect.
    cases={ "base","",0; "no_I","controller","none"; ...
        "raw_I","controller","integrate";"clamp","controller","conditional"; ...
        "relax_limit","uMax",7; "low_voltage","vMax",4; ...
        "no_delay","delay",0;"delay_3","delay",3;"delay_5","delay",5; ...
        "frictionless","friction","off";"viscous","friction","viscous"; ...
        "coulomb","friction","coulomb";"stribeck","friction","stribeck"; ...
        "rigid","elastic",false;"no_clearance","gap",0; ...
        "cold","thermal",false;"tau_069ms","L",0.00069*p.R; ...
        "K_alt","K",.135*p.N; "lower_Fc","Fc",p.Fc*.75;"higher_Fc","Fc",p.Fc*1.25; ...
        "lower_stiffness","spring",p.spring*.75;"higher_stiffness","spring",p.spring*1.25; ...
        "joint_stress","",0};
    summary=zeros(size(cases,1),8);
    for k=1:size(cases,1)
        c=p;
        if cases{k,2}~=""
            c.(cases{k,2})=cases{k,3};
        elseif k>1
            c.controller="conditional"; c.delay=5; c.L=.00069*c.R;
            c.spring=.75*c.spring; c.Fc=1.25*c.Fc; c.vMax=4;
        end
        y=run(c);
        summary(k,:)=[rmsGap(y.q,ref.q) rmsGap(y.tau,ref.tau) ...
            pairGap(y.q) pairGap(y.tau) nnz(abs(y.raw)>c.uMax) ...
            nnz(abs(y.voltage)>=c.vMax) max(abs(y.i),[],'all') max(y.temp,[],'all')];
    end
    assert(all(summary(2:end,1)>0),'A perturbation has no response.');
    scenario=vertcat(cases{:,1});
    out=addvars(array2table(summary,'VariableNames',{'delta_q_rad','delta_tau_Nm', ...
        'pair_q_rad','pair_tau_Nm','effort_clip_ticks','voltage_clip_ticks', ...
        'abs_peak_A','max_proxy_C'}),scenario,'Before',1);
    disp(out);
    disp(convergence)
    disp(r)
    writetable(out,fullfile(root,'results','mechanism_checks.csv'));
    steps=table(fields',scale',convergence(:,1),convergence(:,2), ...
        'VariableNames',{'field','scale','rms_250_125','rms_125_62p5'});
    writetable(steps,fullfile(root,'results','nonlinear_convergence.csv'));
end

function t=firstCross(w)
    t=zeros(1,size(w,2));
    for j=1:size(w,2)
        ix=find(sign(w(139,j))*w(140:end,j)<=0,1);
        assert(~isempty(ix) && w(139,j)~=0);
        t(j)=ix;
    end
end

function v=rmsGap(a,b)
    v=sqrt(mean((a-b).^2,'all'));
end

function v=pairGap(a)
    v=rmsGap(a(140:339,1:2:end),a(140:339,2:2:end));
end
