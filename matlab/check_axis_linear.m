% AS-005B. Virtual linear-axis solver check only. No hardware parameters.
% These six short diagnostics have no paired histories or phase-1 dataset IDs.
checkAxis(fileparts(fileparts(mfilename('fullpath'))));

function checkAxis(root)
    % SI units. Horizontal rigid axis, ideal reduction, upstream viscous drag.
    R=1; L=0.004; kt=0.08; ke=0.08; N=6; b=0.012; kp=8;
    Ja=N^2*5e-5; Jref=0.006; ratios=[0.5 1];
    Ts=0.001; t=(0:1200)'*Ts; steps=Ts./[2 4 8];
    assert(steps(1)<=L/R/8 && all(diff(steps)<0));
    names=["step";"sine";"reversal"];
    % Reverse at 20 ms while both speed and torque are still positive.
    requests=[0.04*ones(size(t)),0.25/(2*pi)*sin(2*pi*t),0.04*(1-2*(t>=0.020))];
    % Fixed comparison scales [A rad rad/s N*m], not actuator ratings.
    scales=[1 0.1 2 0.25];
    [~,mdl]=fileparts(tempname);
    load_system('simulink');
    new_system(mdl);
    guard=onCleanup(@() close_system(mdl,0));
    buildAxis(mdl,kp,Ts);
    rows=cell(6,1);
    q=zeros(numel(t),3,2);
    for j=1:2
        JL=ratios(j)*Jref;
        % Simulink plant states [i q w]. V=kp*(r-q) is wired externally.
        A=[-R/L 0 -ke*N/L; 0 0 1; N*kt/(Ja+JL) 0 -b/(Ja+JL)];
        B=[1/L;0;0];
        set_param([mdl '/Plant'],'A',mat2str(A,17),'B',mat2str(B,17));
        % Independent exact ZOH propagation, reordered states [q w i].
        F=[0 1 0; 0 -b/(Ja+JL) N*kt/(Ja+JL); -kp/L -ke*N/L -R/L];
        assert(all(real(eig(F))<0));
        E=expm(Ts*[F [0;0;kp/L]; zeros(1,4)]);
        for k=1:3
            r=requests(:,k);
            x=zeros(numel(t),3);
            for n=1:numel(t)-1
                x(n+1,:)=(E(1:3,:)*[x(n,:) r(n)]')';
            end
            exact=[x(:,[3 1 2]) JL*(x*F(2,:)')];
            solutions=cell(3,1);
            rmsErr=zeros(3,4);
            for m=1:3
                input=Simulink.SimulationInput(mdl);
                input=input.setVariable('axisReference',[t r]);
                input=input.setModelParameter('FixedStep',num2str(steps(m),17));
                output=sim(input);
                grid=output.tout(:);
                stride=round(Ts/steps(m));
                expected=(0:stride*(numel(t)-1))'*steps(m);
                assert(isequal(size(grid),size(expected)) && max(abs(grid-expected))<1e-11);
                assert(max(abs(grid(1:stride:end)-t))<1e-11);
                z=output.axisStates(1:stride:end,:);
                assert(isequal(size(z),size(x)) && all(z(1,:)==0) && all(isfinite(z),'all'));
                % Same sensor plane from the upstream torque balance.
                drive=N*kt*z(:,1)-b*z(:,3);
                y=[z drive-Ja*drive/(Ja+JL)];
                solutions{m}=y;
                rmsErr(m,:)=sqrt(mean((y-exact).^2,1));
            end
            d1=max(sqrt(mean((solutions{1}-solutions{2}).^2,1))./scales);
            d2=max(sqrt(mean((solutions{2}-solutions{3}).^2,1))./scales);
            assert(max([d1 d2 rmsErr(3,:)./scales])<1e-3);
            assert(d2<d1 && max(rmsErr(3,:)./scales)<max(rmsErr(1,:)./scales));
            % First strictly positive to nonpositive sample on the 1 ms clock.
            events=zeros(4,2);
            allRuns=[solutions;{exact}];
            for m=1:4
                for c=1:2
                    v=allRuns{m}(:,c+2);
                    ix=find(v(1:end-1)>0 & v(2:end)<=0,1);
                    assert(~isempty(ix),'Expected a downward crossing in this diagnostic.');
                    events(m,c)=ix;
                end
            end
            offset=max(max(events)-min(events));
            assert(offset<=1);
            if k==3
                assert(all(events>20,'all'),'Crossings must follow the reversal.');
            end
            q(:,k,j)=y(:,2);
            rows{3*(j-1)+k}=table("development_only",names(k),ratios(j),JL, ...
                numel(t),d1,d2,rmsErr(3,1),rmsErr(3,2),rmsErr(3,3),rmsErr(3,4), ...
                events(3,1),events(3,2),offset,max(abs(y(:,4))), ...
                'VariableNames',{'scope','reference','J_load_over_J_ref','J_load_kg_m2', ...
                'samples','rms_fraction_500us_vs_250us','rms_fraction_250us_vs_125us', ...
                'zoh_rmse_A','zoh_rmse_rad','zoh_rmse_rad_s','zoh_rmse_Nm', ...
                'speed_down_ms','torque_down_ms','max_crossing_spread_ms','peak_abs_Nm'});
        end
    end
    delta=max(abs(q(:,:,1)-q(:,:,2)),[],1)';
    assert(all(delta>1e-5),'Load change did not affect the trajectory.');
    report=vertcat(rows{:});
    report.load_pair_peak_position_gap_rad=[delta;delta];
    disp(report)
    writetable(report,fullfile(root,'results','axis_linear_check.csv'));
end

function buildAxis(mdl,kp,Ts)
    set_param(mdl,'SolverType','Fixed-step','Solver','ode4','StopTime','1.2', ...
        'SaveTime','on','TimeSaveName','tout','SaveOutput','off', ...
        'ReturnWorkspaceOutputs','on');
    add_block('simulink/Sources/From Workspace',[mdl '/Reference'], ...
        'VariableName','axisReference','SampleTime',num2str(Ts),'Interpolate','off', ...
        'OutputAfterFinalValue','Holding final value');
    add_block('simulink/Math Operations/Sum',[mdl '/Error'],'Inputs','+-');
    add_block('simulink/Math Operations/Gain',[mdl '/P'],'Gain',num2str(kp));
    add_block('simulink/Continuous/State-Space',[mdl '/Plant'], ...
        'A','zeros(3)','B','zeros(3,1)','C','eye(3)','D','zeros(3,1)','X0','zeros(3,1)');
    add_block('simulink/Math Operations/Gain',[mdl '/Position'], ...
        'Gain','[0 1 0]','Multiplication','Matrix(K*u)');
    add_block('simulink/Sinks/To Workspace',[mdl '/Log'], ...
        'VariableName','axisStates','SaveFormat','Array','MaxDataPoints','inf');
    add_line(mdl,'Reference/1','Error/1');
    add_line(mdl,'Error/1','P/1');
    add_line(mdl,'P/1','Plant/1');
    add_line(mdl,'Plant/1','Log/1');
    add_line(mdl,'Plant/1','Position/1');
    add_line(mdl,'Position/1','Error/2');
end
