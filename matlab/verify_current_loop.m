% Development only. No formal trajectory or split is loaded.
verifyCurrentLoop(fileparts(fileparts(mfilename('fullpath'))));

function verifyCurrentLoop(root)
    p=ascope.parameters();
    pulseError=checkPulse(p);
    tick=(0:400)';
    t=tick*p.Ts;
    gentle=0.25/(2*pi)*sin(2*pi*t);
    reverse=0.19*(tick>=20)-0.38*(tick>=65)+0.19*(tick>=110);
    command=[gentle gentle reverse reverse -reverse zeros(size(t))];
    ratio=[0.5 1 0.5 1 1 1];
    q0=zeros(size(ratio));
    names=["sine" "sine" "reversal" "reversal"];
    base=ascope.current_loop(p,command,ratio,q0);
    ideal=ascope.rollout(p,command,ratio,q0);
    assert(isequal(fieldnames(ideal),fieldnamesFirst(base,15)));
    assert(all(base.i(:,6)==0 & base.q(:,6)==0 & base.tau(:,6)==0));
    assert(all(base.temp(:,6)==p.ambient));
    assert(max(abs(base.tau(:,4)+base.tau(:,5)))<1e-10);
    assert(max(abs(base.q(:,4)+base.q(:,5)))<1e-10);
    assert(max(abs(base.temp(:,4)-base.temp(:,5)))<1e-10);
    assert(max(abs(base.q(:,3)-base.q(:,4)))>1e-4);
    assert(all(abs(ideal.voltage)<p.vMax,'all'));
    % If R stays constant, Ki has identical dynamics in v1 across matched K.
    % Check the same contrast with the sampled voltage controller.
    cold=p;
    cold.thermal=false;
    coldIdeal=ascope.rollout(cold,reverse,1,0);
    coldFinite=ascope.current_loop(cold,reverse,1,0);
    cold.K=0.8*p.K;
    coldIdeal80=ascope.rollout(cold,reverse,1,0);
    coldFinite80=ascope.current_loop(cold,reverse,1,0);
    assert(all(abs([coldIdeal.voltage;coldIdeal80.voltage])<p.vMax));
    assert(~any([coldFinite.vSatCount;coldFinite80.vSatCount]));
    idealGap=rmsDifference(coldIdeal.tau,coldIdeal80.tau,1);
    finiteGap=rmsDifference(coldFinite.tau,coldFinite80.tau,1);
    assert(idealGap<1e-10 && finiteGap>1e-3);
    fprintf('Isothermal shaft RMS change at 0.8K: %.8g / %.8g Nm\n',idealGap,finiteGap);
    % No future commands may affect a prefix of the simulation.
    shorter=ascope.current_loop(p,command(1:99,:),ratio,q0);
    for key=string(fieldnames(base))'
        assert(isequal(shorter.(key),base.(key)(1:99,:)));
    end
    settings=["finite","ideal","slow_100Hz","fast_350Hz","sample_2kHz", ...
        "sample_8kHz","delay_one","adc_10mA","bias_30mA","sensor_160us", ...
        "matched_K80","matched_K120","ideal_K80","ideal_K120", ...
        "plant_K80","plant_K120","rail_2V","rail_2V_no_aw","rail_12V_no_aw"];
    rows=cell(4*numel(settings),1);
    for j=1:numel(settings)
        s=p;
        s.inner=struct();
        label=settings(j);
        switch label
            case "slow_100Hz"
                s.inner.hz=100;
            case "fast_350Hz"
                s.inner.hz=350;
            case "sample_2kHz"
                s.inner.updates=2;
            case "sample_8kHz"
                s.inner.updates=8;
            case "delay_one"
                s.inner.delay=1;
            case "adc_10mA"
                s.inner.quantum=0.01;
            case "bias_30mA"
                s.inner.bias=0.03;
            case "sensor_160us"
                s.inner.sensorTau=160e-6;
            case {"matched_K80","ideal_K80"}
                s.K=p.K*0.8;
            case {"matched_K120","ideal_K120"}
                s.K=p.K*1.2;
            case "plant_K80"
                s.inner.kRatio=0.8;
            case "plant_K120"
                s.inner.kRatio=1.2;
            case {"rail_2V","rail_2V_no_aw"}
                s.vMax=2;
        end
        if endsWith(label,"no_aw")
            s.inner.aw=0;
        end
        if label=="finite"
            z=base;
        elseif label=="ideal"
            z=ideal;
        elseif startsWith(label,"ideal")
            z=ascope.rollout(s,command,ratio,q0);
        else
            z=ascope.current_loop(s,command,ratio,q0);
        end
        if startsWith(label,"ideal")
            assert(all(abs(z.voltage)<s.vMax,'all'));
            vFraction=nan(1,4); % Ideal source does not expose substep counts.
            ref=ideal;
        else
            updates=4;
            if isfield(s.inner,'updates')
                updates=s.inner.updates;
            end
            vFraction=sum(z.vSatCount,1)/(updates*(numel(t)-1));
            ref=base;
            assert(all(abs(z.voltage)<=s.vMax,'all'));
            assert(all(vFraction>=0 & vFraction<=1));
        end
        if label=="rail_2V"
            tight=z;
            assert(all(vFraction(3:4)>0));
        elseif label=="rail_2V_no_aw"
            assert(max(abs(tight.i(:,4)-z.i(:,4)))>1e-3);
        elseif label=="rail_12V_no_aw"
            assert(all(vFraction(1:4)==0) && isequal(z,base));
        end
        for col=1:4
            a=z.applied(:,col)-z.q(:,col);
            b=z.demand(:,col)-z.i(:,col);
            rows{4*(j-1)+col}=table(label,names(col),ratio(col),numel(t), ...
                norm(a)/sqrt(numel(t)),norm(b)/sqrt(numel(t)), ...
                max(abs(z.i(:,col))),max(abs(z.tau(:,col))), ...
                nnz(abs(z.raw(1:end-1,col))>s.uMax),vFraction(col), ...
                rmsDifference(z.q,ref.q,col),rmsDifference(z.tau,ref.tau,col), ...
                rmsDifference(z.q,ideal.q,col),rmsDifference(z.tau,ideal.tau,col), ...
                'VariableNames',{'variant','request','load_ratio','samples', ...
                'tracking_rmse_rad','current_error_rms_A','peak_current_A', ...
                'peak_shaft_Nm','outer_clip_ticks','inner_voltage_clip_fraction', ...
                'q_rms_vs_family_rad','shaft_rms_vs_family_Nm', ...
                'q_rms_vs_ideal_rad','shaft_rms_vs_ideal_Nm'});
        end
    end
    result=vertcat(rows{:});
    % Change the RK grid only. Both controller clocks stay fixed.
    tests=cell(4,1);
    for j=1:2
        s=p;
        coarse=base;
        if j==2
            s.vMax=2;
            coarse=tight;
        end
        for sub=[16 32]
            s.sub=sub;
            fine=ascope.current_loop(s,command,ratio,q0);
            err=@(a,b)max(sqrt(mean((a(:,1:4)-b(:,1:4)).^2,1)));
            errors=[err(fine.q,coarse.q),err(fine.i,coarse.i), ...
                err(fine.tau,coarse.tau),err(fine.iSense,coarse.iSense), ...
                err(fine.voltage,coarse.voltage)];
            score=max(errors./[0.25 5 3 5 12]);
            assert(score<1e-3,'Halving check failed.');
            crossings=zeros(2,4);
            for w=1:4
                for col=3:4
                    values={coarse.i,fine.i,coarse.tau,fine.tau};
                    v=values{w}(:,col);
                    ix=find(tick>66 & [false;v(1:end-1)>0] & v<=0,1);
                    assert(~isempty(ix));
                    crossings(col-2,w)=tick(ix);
                end
            end
            spread=max(abs(crossings(:,[1 3])-crossings(:,[2 4])),[],'all');
            assert(spread<=1);
            tests{2*j-2+sub/16}=array2table([s.vMax sub/2 sub errors score spread], ...
                'VariableNames',{'rail_V','coarse_sub','fine_sub','rms_q_rad', ...
                'rms_current_A','rms_shaft_Nm','rms_sensed_A','rms_voltage_V', ...
                'max_scaled_rms','max_downcross_delta_ms'});
            coarse=fine;
        end
    end
    convergence=vertcat(tests{:});
    disp(convergence)
    disp(result(result.request=="reversal" & result.load_ratio==1,:))
    writetable(result,fullfile(root,'results','current_loop.csv'));
    writetable(convergence,fullfile(root,'results','current_loop_grid.csv'));
    controls=table(pulseError,idealGap,finiteGap,'VariableNames', ...
        {'pulse_max_abs_SI','isothermal_ideal_80K_rms_Nm','isothermal_finite_80K_rms_Nm'});
    writetable(controls,fullfile(root,'results','current_loop_controls.csv'));
end

function err=checkPulse(p)
    % One 1 ms held voltage, rigid and frictionless, fixed temperature.
    p.thermal=false;
    p.elastic=false;
    p.friction="off";
    p.delay=0;
    p.sub=32;
    p.inner=struct('updates',1);
    x=ascope.current_loop(p,[0.02;0],1,0);
    V=(2*pi*200*p.L)*p.kp*0.02/p.K;
    G=[-p.R/p.L -p.K/p.L 0 V/p.L; p.K/(p.Ja+p.Jref) 0 0 0;0 1 0 0;zeros(1,4)];
    exact=expm(p.Ts*G)*[0;0;0;1];
    err=max(abs(exact(1:3)-[x.i(2);x.v(2);x.q(2)]));
    assert(err<1e-7 && abs(V-x.voltage(1))<1e-12);
    fprintf('Pulse maximum state error (SI) %.8g\n',err);
end

function d=rmsDifference(a,b,c)
    d=sqrt(mean((a(:,c)-b(:,c)).^2));
end

function keys=fieldnamesFirst(s,n)
    keys=fieldnames(s);
    keys=keys(1:n);
end
