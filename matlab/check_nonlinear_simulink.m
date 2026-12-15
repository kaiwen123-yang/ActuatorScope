% AS-006S. Two independent development commands, no training or test data.
% Run from the repository root: run('matlab/check_nonlinear_simulink.m')
% Builds an unsaved block diagram. Only the reference and constants are shared.
checkNonlinearAxis(fileparts(fileparts(mfilename('fullpath'))));

function checkNonlinearAxis(root)
    p=ascope.parameters();
    assert(p.controller=="backcalc" && p.delay==1 && p.friction=="bristle");
    assert(p.thermal && p.elastic && p.gap>0 && p.Ts==0.001);
    t=(0:360)'*p.Ts;
    ref=zeros(numel(t),2);
    ref(21:35,:)=repmat([0.19 0.28],15,1);
    ref(36:49,:)=0.18;
    after=-0.055+0.02*sin(2*pi*(t(50:end)-t(50)));
    ref(50:end,:)=[after after];
    ratio=1;
    [~,mdl]=fileparts(tempname);
    load_system('simulink');
    new_system(mdl);
    guard=onCleanup(@() close_system(mdl,0));
    buildPlant(mdl,p,ratio);
    % These are logging scales in SI, not device tolerances or ratings.
    scales=[5 .25 10 .25 10 .01 20 3 .25 10 3 3 1 12 5];
    columns={'i','a','v','q','w','bristle','temp','integ','applied', ...
        'raw','u','tau','fric','voltage','demand'};
    steps=[8 16];
    stats=cell(2,1);
    for wave=1:2
        runs=cell(2,1);
        peak=zeros(2,15);
        for j=1:2
            p.sub=steps(j);
            h=p.Ts/p.sub;
            input=Simulink.SimulationInput(mdl);
            input=input.setVariable('ascopeSimReference',[t ref(:,wave)]);
            input=input.setModelParameter('FixedStep',num2str(h,17));
            out=sim(input);
            grid=out.tout(:);
            expected=(0:p.sub*(numel(t)-1))'*h;
            assert(isequal(size(grid),size(expected)) && max(abs(grid-expected))<1e-11);
            z=out.axisSignals(1:p.sub:end,:);
            assert(isequal(size(z),[numel(t) 15]) && all(isfinite(z),'all'));
            assert(isequal(z(:,9),[0;ref(1:end-1,wave)]),'Incorrect delay.');
            assert(all(z(1,1:6)==0) && z(1,7)==p.ambient && z(1,8)==0);
            runs{j}=z;
            % Evaluate the MATLAB implementation only after Simulink returns.
            original=ascope.rollout(p,ref(:,wave),ratio,0);
            for col=1:numel(columns)
                peak(j,col)=max(abs(z(:,col)-original.(columns{col})));
            end
            fprintf('Wave %d sub=%d maximum absolute differences in column order:\n',wave,p.sub);
            disp(peak(j,:))
            assert(max(peak(j,:)./scales)<1e-8,'Cross-implementation mismatch.');
        end
        final=runs{2};
        rmsFraction=max(sqrt(mean((runs{1}-final).^2,1))./scales);
        clipped=nnz(abs(final(:,10))>p.uMax);
        voltLimit=nnz(abs(final(:,14))>=p.vMax);
        twist=max(abs(final(:,2)-final(:,4)));
        assert(rmsFraction<1e-3 && clipped>0 && twist>p.gap);
        assert(max(abs(final(:,13)))>0 && max(final(:,7))>p.ambient);
        stats{wave}=table("development_only",string(char('A'+wave-1)),ratio, ...
            numel(t),clipped,voltLimit,twist,max(final(:,7))-p.ambient, ...
            max(peak(1,:)./scales),max(peak(2,:)./scales),rmsFraction, ...
            max(peak(:,1)),max(peak(:,4)),max(peak(:,12)),max(peak(:,13)), ...
            max(peak(:,7)),max(peak(:,8)),max(peak(:,14)), ...
            'VariableNames',{'scope','wave','J_load_over_J_ref','samples', ...
            'torque_limited_samples','voltage_limited_samples','peak_twist_rad', ...
            'peak_rise_degC','max_scaled_error_sub8','max_scaled_error_sub16', ...
            'simulink_rms_fraction_125us_vs_62p5us','max_error_A', ...
            'max_error_load_rad','max_error_shaft_Nm','max_error_friction_Nm', ...
            'max_error_temp_degC','max_error_integral_Nm','max_error_V'});
    end
    report=vertcat(stats{:});
    disp(report)
    writetable(report,fullfile(root,'results','nonlinear_simulink.csv'));
end

function buildPlant(m,p,ratio)
    set_param(m,'SolverType','Fixed-step','Solver','ode4','StopTime','0.36', ...
        'SaveTime','on','TimeSaveName','tout','SaveOutput','off', ...
        'AlgebraicLoopMsg','error','ReturnWorkspaceOutputs','on');
    period=num2str(p.Ts,17);
    % Seven continuous states. The integral of the controller is discrete.
    states={'Current','Angle','Speed','LoadAngle','LoadSpeed','Bristle','Heat'};
    for j=1:numel(states)
        add_block('simulink/Continuous/Integrator',[m '/' states{j}],'InitialCondition','0');
    end
    add_block('simulink/Sources/From Workspace',[m '/Request'], ...
        'VariableName','ascopeSimReference','SampleTime',period, ...
        'Interpolate','off','OutputAfterFinalValue','Holding final value');
    add_block('simulink/Discrete/Unit Delay',[m '/Integral'], ...
        'SampleTime',period,'InitialCondition','0');
    node('Applied','Discrete/Unit Delay',{'Request'},'SampleTime',period,'InitialCondition','0');
    node('Ahold','Discrete/Zero-Order Hold',{'Angle'},'SampleTime',period);
    node('Vhold','Discrete/Zero-Order Hold',{'Speed'},'SampleTime',period);
    sumNode('Error','+-',{'Applied','Ahold'});
    gain('Proportional','Error',p.kp);
    gain('Derivative','Vhold',p.kd);
    sumNode('Raw','+-+',{'Proportional','Derivative','Integral'});
    limit('Torque','Raw',p.uMax);
    gain('Demand','Torque',1/p.K);
    sumNode('Residual','+-',{'Torque','Raw'});
    gain('Correct','Residual',p.Ts*p.aw);
    gain('Integrate','Error',p.Ts*p.ki);
    sumNode('Next','+++',{'Integral','Correct','Integrate'});
    wire('Next','Integral',1);

    % Electrical path, back EMF, thermal losses and cooling.
    gain('ResistanceChange','Heat',p.R*p.alpha);
    node('R','Math Operations/Bias',{'ResistanceChange'},'Bias',num2str(p.R,17));
    gain('BackEMF','Speed',p.K);
    product('RequestedDrop',{'R','Demand'});
    sumNode('UnclippedVoltage','++',{'RequestedDrop','BackEMF'});
    limit('Voltage','UnclippedVoltage',p.vMax);
    product('OhmicDrop',{'R','Current'});
    sumNode('Inductor','+--',{'Voltage','BackEMF','OhmicDrop'});
    gain('CurrentRate','Inductor',1/p.L);
    wire('CurrentRate','Current',1);
    product('Dissipation',{'Current','OhmicDrop'});
    gain('Cooling','Heat',p.cool);
    sumNode('NetHeat','+-',{'Dissipation','Cooling'});
    gain('HeatingRate','NetHeat',1/p.heat);
    wire('HeatingRate','Heat',1);
    node('Temperature','Math Operations/Bias',{'Heat'},'Bias',num2str(p.ambient,17));

    % Bristle dynamics driven by the rotor speed scaled to output units.
    product('SpeedSquare',{'Speed','Speed'});
    gain('Exponent','SpeedSquare',-1/p.vs^2);
    node('Stribeck','Math Operations/Math Function',{'Exponent'},'Operator','exp');
    gain('ExtraDrag','Stribeck',p.Fs-p.Fc);
    node('Bound','Math Operations/Bias',{'ExtraDrag'},'Bias',num2str(p.Fc,17));
    node('Magnitude','Math Operations/Abs',{'Speed'});
    gain('ContactDrag','Bristle',p.sigma);
    node('Relax','Math Operations/Product',{'Magnitude','ContactDrag','Bound'},'Inputs','**/');
    sumNode('DeflectionRate','+-',{'Speed','Relax'});
    wire('DeflectionRate','Bristle',1);
    gain('Viscous','Speed',p.b);
    sumNode('Friction','++',{'Viscous','ContactDrag'});

    % Torsional spring and gated damping transmit equal and opposite torque.
    sumNode('Twist','+-',{'Angle','LoadAngle'});
    gain('GapRatio','Twist',1/p.gap);
    node('Gate','Math Operations/Trigonometric Function',{'GapRatio'},'Operator','tanh');
    gain('FreePlay','Gate',p.gap);
    sumNode('ActiveTwist','+-',{'Twist','FreePlay'});
    gain('Spring','ActiveTwist',p.spring);
    sumNode('Slip','+-',{'Speed','LoadSpeed'});
    product('CoupledSlip',{'Gate','Gate','Slip'});
    gain('Damper','CoupledSlip',p.damper);
    sumNode('Shaft','++',{'Spring','Damper'});
    gain('Motor','Current',p.K);
    sumNode('RotorTorque','+--',{'Motor','Friction','Shaft'});
    gain('Acceleration','RotorTorque',1/p.Ja);
    gain('LoadAcceleration','Shaft',1/(ratio*p.Jref));
    wire('Acceleration','Speed',1);
    wire('Speed','Angle',1);
    wire('LoadAcceleration','LoadSpeed',1);
    wire('LoadSpeed','LoadAngle',1);

    signals=[states(1:6) {'Temperature','Integral','Applied','Raw','Torque', ...
        'Shaft','Friction','Voltage','Demand'}];
    node('Signals','Signal Routing/Mux',signals,'Inputs',num2str(numel(signals)));
    node('Log','Sinks/To Workspace',{'Signals'}, ...
        'VariableName','axisSignals','SaveFormat','Array','MaxDataPoints','inf');

    function node(name,lib,sources,varargin)
        add_block(['simulink/' lib],[m '/' name],varargin{:});
        for u=1:numel(sources)
            wire(sources{u},name,u);
        end
    end
    function wire(source,name,port)
        add_line(m,[source '/1'],[name '/' num2str(port)]);
    end
    function gain(name,source,value)
        node(name,'Math Operations/Gain',{source},'Gain',num2str(value,17));
    end
    function sumNode(name,signs,sources)
        node(name,'Math Operations/Sum',sources,'Inputs',signs);
    end
    function product(name,sources)
        node(name,'Math Operations/Product',sources,'Inputs',repmat('*',1,numel(sources)));
    end
    function limit(name,source,value)
        node(name,'Discontinuities/Saturation',{source}, ...
            'UpperLimit',num2str(value,17),'LowerLimit',num2str(-value,17));
    end
end
