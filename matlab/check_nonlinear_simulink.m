% AS-006S. Two independent development commands, no training or test data.
% Run from the repository root: run('matlab/check_nonlinear_simulink.m')
% Exports a standalone, self-contained demo only if the SLX does not exist.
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
    modelFile=fullfile(root,'matlab','ActuatorScope_AK60.slx');
    if isfile(modelFile)
        [~,mdl]=fileparts(tempname);
    else
        mdl='ActuatorScope_AK60';
    end
    assert(~bdIsLoaded(mdl),'Model already loaded. Save and close it first.');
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
            if wave==1 && j==1
                verified=out.axisSignals;
            end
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
    csv=fullfile(root,'results','nonlinear_simulink.csv');
    if ~isfile(csv)
        writetable(report,csv);
    else
        old=readtable(csv,'TextType','string');
        assert(isequal(old(:,1:2),report(:,1:2)) && ...
            all(abs(old{:,3:end}-report{:,3:end})<1e-12,'all'),'Stored results differ.');
    end
    if ~isfile(modelFile)
        exportDemo(mdl,modelFile,[t ref(:,1)],verified);
    end
end

function exportDemo(m,file,request,verified)
    set_param(m,'FixedStep','0.000125','Description', ...
        'Virtual single axis. Development waveform A. No hardware interface.');
    ws=get_param(m,'ModelWorkspace');
    assignin(ws,'ascopeSimReference',request);
    % Route logging taps separately so the main diagram shows the power path.
    signals={'Current','Angle','Speed','LoadAngle','LoadSpeed','Bristle', ...
        'Temperature','Integral','Applied','Raw','Torque','Shaft', ...
        'Friction','Voltage','Demand'};
    taps=cell(size(signals));
    tags=taps;
    for k=1:numel(signals)
        source=signals{k};
        target=['Signals/' num2str(k)];
        delete_line(m,[source '/1'],target);
        taps{k}=['Record ' source];
        tags{k}=['Read ' source];
        add_block('simulink/Signal Routing/Goto',[m '/' taps{k}], ...
            'GotoTag',source,'TagVisibility','global','ShowName','off');
        add_block('simulink/Signal Routing/From',[m '/' tags{k}], ...
            'GotoTag',source,'ShowName','off');
        add_line(m,[source '/1'],[taps{k} '/1']);
        add_line(m,[tags{k} '/1'],target);
    end
    add_block('simulink/Sinks/Scope',[m '/Position scope'],'NumInputPorts','3');
    add_line(m,'Read Applied/1','Position scope/1');
    add_line(m,'Read Angle/1','Position scope/2');
    add_line(m,'Read LoadAngle/1','Position scope/3');
    group('Telemetry',[tags {'Signals','Log','Position scope'}],'lightBlue');
    group('Position control',[{'Applied','Integral','Ahold','Vhold','Error', ...
        'Proportional','Derivative','Raw','Torque','Demand','Residual','Correct', ...
        'Integrate','Next'} taps([8 9 10 11 15])],'lightBlue');
    group('Electrical and thermal',[{'Current','Heat','ResistanceChange','R', ...
        'BackEMF','RequestedDrop','UnclippedVoltage','Voltage','OhmicDrop', ...
        'Inductor','CurrentRate','Dissipation','Cooling','NetHeat','HeatingRate', ...
        'Temperature'} taps([1 7 14])],'yellow');
    group('Bristle friction',[{'Bristle','SpeedSquare','Exponent','Stribeck', ...
        'ExtraDrag','Bound','Magnitude','ContactDrag','Relax','DeflectionRate', ...
        'Viscous','Friction'} taps([6 13])],'orange');
    group('Elastic coupling',[{'Twist','GapRatio','Gate','FreePlay','ActiveTwist', ...
        'Spring','Slip','CoupledSlip','Damper','Shaft'} taps(12)],'green');
    group('Rotor and load',[{'Angle','Speed','LoadAngle','LoadSpeed','Motor', ...
        'RotorTorque','Acceleration','LoadAcceleration'} taps(2:5)],'cyan');
    Simulink.BlockDiagram.arrangeSystem(m,'FullLayout','true');
    set_param(m,'ZoomFactor','FitSystem');
    result=sim(m);
    err=max(abs(result.axisSignals-verified),[],'all');
    assert(err<1e-10,'Grouped model differs from the verified signals.');
    assert(~isfile(file),'Refusing to replace a model.');
    save_system(m,file);
    fprintf('Standalone development model: maximum error over 15 channels %.3g\n',err);
    function group(name,blocks,color)
        handles=cellfun(@(x)get_param([m '/' x],'Handle'),blocks);
        Simulink.BlockDiagram.createSubsystem(handles,'Name',name);
        path=[m '/' name];
        set_param(path,'BackgroundColor',color);
        Simulink.BlockDiagram.arrangeSystem(path,'FullLayout','true');
        set_param(path,'ZoomFactor','FitSystem');
    end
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
