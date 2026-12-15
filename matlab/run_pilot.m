% ActuatorScope AS-003. Synthetic, dimensionless PI memory experiment.
% Run this script in MATLAB R2025b with Simulink. No hardware interface.
actuatorScopePilot(fileparts(mfilename('fullpath')));

function actuatorScopePilot(folder)
    model = 'ActuatorScope_PI';
    out = fullfile(fileparts(folder),'results');
    assert(~bdIsLoaded(model),'Close the ActuatorScope_PI model before running.');
    if ~isfolder(out)
        mkdir(out);
    end
    file = fullfile(folder,[model '.slx']);
    if isfile(file)
        load_system(file);
    else
        load_system('simulink');
        new_system(model);
        onError = onCleanup(@() closeGeneratedIfDirty(model));
        buildDiagram(model);
        save_system(model,file);
        clear onError
    end
    guard = onCleanup(@() close_system(model,0));
    beta = [0; 0.01; 0.02];
    peak = zeros(size(beta));
    cross = zeros(numel(beta),2);
    state = zeros(numel(beta),2);
    trace = table();
    for j = 1:numel(beta)
        in = Simulink.SimulationInput(model);
        in = in.setBlockParameter([model '/Back calculation'],'Gain',num2str(beta(j),16));
        output = sim(in);
        t = round(output.tout(:)*1000);
        assert(isequal(t,(0:200)'),'Unexpected time grid.');
        n = numel(t);
        read = @(name) reshape(output.get(name).Data,n,2);
        r = read('request');
        y = read('torque');
        x = read('memory');
        u = read('clipped');
        expectedRequest = [repmat([1.1 1.8],40,1);1.2*ones(10,2);-0.5*ones(n-50,2)];
        assert(max(abs(r-expectedRequest),[],'all')<1e-12,'Request mismatch.');
        [refX,refY,refU] = referencePI(expectedRequest,beta(j));
        maxError = max(abs([x-refX,y-refY,u-refU]),[],'all');
        assert(maxError<1e-11,'Independent recurrence check failed.');
        % At t = 50 ms, the new request is visible before the state update.
        paired = t>=40 & t<=50;
        assert(max(abs(y(paired,1)-y(paired,2)))<1e-12);
        assert(all(r(paired,1)==r(paired,2)));
        assert(all(u(t<50,:)==1,'all'));
        state(j,:) = x(t==50,:);
        peak(j) = max(abs(y(t>=50,1)-y(t>=50,2)));
        for k = 1:2
            ix = find(t>=50 & y(:,k)<=0,1,'first');
            assert(~isempty(ix),'No zero crossing in the observation horizon.');
            cross(j,k) = t(ix)-50;
        end
        b = repmat(beta(j),n,1);
        part = array2table([b t r x u y],'VariableNames', ...
            {'beta','time_ms','request_A','request_B','state_A','state_B', ...
             'clipped_A','clipped_B','torque_A','torque_B'});
        trace = [trace; part]; %#ok<AGROW>
        fprintf('beta=%.2f  max solver difference %.3g\n',beta(j),maxError);
    end
    summary = array2table([beta state peak cross cross(:,2)-cross(:,1)], ...
        'VariableNames',{'beta','state_A','state_B','max_torque_gap', ...
        'A_zero_ms','B_zero_ms','zero_time_gap_ms'});
    assert(peak(1)>0.1 && peak(3)<1e-12);
    assert(cross(1,2)>cross(1,1) && cross(3,1)==cross(3,2));
    disp(summary)
    writetable(summary,fullfile(out,'pilot_summary.csv'));
    writetable(trace,fullfile(out,'pilot_traces.csv'));
    plotResponses(trace,summary,fullfile(out,'pilot_response.png'));
end

function plotResponses(trace,summary,target)
    fig = figure('Visible','off','Color','white','Position',[100 100 1000 425]);
    guard = onCleanup(@() close(fig));
    theme(fig,'light');
    layout = tiledlayout(fig,1,3,'Padding','compact','TileSpacing','compact');
    title(layout,'Matched recent inputs, different saturation histories', ...
        'FontSize',16,'Color',[0.10 0.19 0.29]);
    subtitle(layout,'Synthetic PI servo   /   Reversal at time 0   /   Normalized response');
    for k = 1:height(summary)
        ax = nexttile(layout);
        data = trace(trace.beta==summary.beta(k),:);
        time = data.time_ms-50;
        a = plot(ax,time,data.torque_A,'Color',[0 .40 .44],'LineWidth',2.5);
        hold(ax,'on')
        b = plot(ax,time,data.torque_B,'--','Color',[.82 .31 .09],'LineWidth',2);
        xline(ax,0,':','Color',[.3 .35 .45]);
        yline(ax,0,'-','Color',[.4 .45 .5]);
        plot(ax,summary.A_zero_ms(k),0,'o','MarkerFaceColor',a.Color,'Color',a.Color);
        plot(ax,summary.B_zero_ms(k),0,'s','Color',b.Color,'LineWidth',1.5);
        grid(ax,'on')
        set(ax,'Box','off','FontSize',10,'GridAlpha',.1,'XLim',[-10 150], ...
            'YLim',[-1.1 1.15],'XTick',0:30:150);
        title(ax,sprintf('\\beta = %.2f',summary.beta(k)),'FontSize',13);
        subtitle(ax,sprintf('Zero-crossing gap    %d ms',summary.zero_time_gap_ms(k)));
        xlabel(ax,'Time after reversal (ms)');
        if k==1
            ylabel(ax,'Normalized torque');
            legend(ax,[a b],{'History A','History B'},'Location','southwest','Box','off');
        end
    end
    exportgraphics(fig,target,'Resolution',144,'BackgroundColor','white');
end

function closeGeneratedIfDirty(m)
    if bdIsLoaded(m) && strcmp(get_param(m,'Dirty'),'on')
        close_system(m,0);
    end
end

function [x,y,u] = referencePI(r,b)
    x = zeros(size(r)); y = x; u = x;
    for i = 1:size(r,1)
        raw = r(i,:)+x(i,:);
        u(i,:) = max(-1,min(1,raw));
        if i < size(r,1)
            x(i+1,:) = x(i,:)+0.02*r(i,:)+b*(u(i,:)-raw);
            y(i+1,:) = 0.75*y(i,:)+0.25*u(i,:);
        end
    end
end

function buildDiagram(m)
    set_param(m,'SolverType','Fixed-step','Solver','FixedStepDiscrete', ...
        'FixedStep','0.001','StopTime','0.2','SaveTime','on', ...
        'ReturnWorkspaceOutputs','on','SaveOutput','off');
    block = @(lib,name,p,varargin) add_block(['simulink/' lib],[m '/' name], ...
        'Position',p,varargin{:});
    block('Sources/Step','History A and B',[35 95 95 135], ...
        'Time','0.040','Before','[1.1 1.8]','After','[1.2 1.2]','SampleTime','0.001');
    block('Sources/Step','Reverse at 50 ms',[35 190 95 230], ...
        'Time','0.050','Before','0','After','-1.7','SampleTime','0.001');
    block('Math Operations/Sum','Command',[170 123 200 157],'Inputs','++','IconShape','rectangular');
    block('Math Operations/Sum','PI output',[335 125 365 155],'Inputs','++','IconShape','rectangular');
    block('Discontinuities/Saturation','Limit',[475 113 535 153], ...
        'UpperLimit','1','LowerLimit','-1');
    block('Math Operations/Gain','Torque gain',[625 115 683 151],'Gain','0.25');
    block('Math Operations/Sum','Lag',[750 125 780 155],'Inputs','++','IconShape','rectangular');
    block('Discrete/Unit Delay','Torque state',[850 112 905 152],'SampleTime','0.001');
    block('Math Operations/Gain','Lag feedback',[815 225 880 259],'Gain','0.75','Orientation','left');
    block('Math Operations/Sum','Clip residual',[485 246 515 282],'Inputs','+-','IconShape','rectangular');
    block('Math Operations/Gain','Back calculation',[590 235 655 275],'Gain','0');
    block('Math Operations/Gain','Integral gain',[300 340 365 380],'Gain','0.02');
    block('Math Operations/Sum','Accumulate',[705 354 735 396],'Inputs','+++','IconShape','rectangular');
    block('Discrete/Unit Delay','Hidden state',[810 355 865 395],'SampleTime','0.001');
    labels = {'request','clipped','torque','memory'};
    positions = [232 30 332 63;555 30 655 63;997 115 1097 148;997 355 1097 388];
    for k=1:numel(labels)
        block('Sinks/To Workspace',labels{k},positions(k,:), ...
            'VariableName',labels{k},'SaveFormat','Timeseries');
    end
    links = {'History A and B/1','Command/1';'Reverse at 50 ms/1','Command/2'; ...
        'Command/1','PI output/1';'PI output/1','Limit/1';'Limit/1','Torque gain/1'; ...
        'Torque gain/1','Lag/1';'Lag/1','Torque state/1';'Torque state/1','torque/1'; ...
        'Torque state/1','Lag feedback/1';'Lag feedback/1','Lag/2'; ...
        'Limit/1','Clip residual/1';'PI output/1','Clip residual/2'; ...
        'Clip residual/1','Back calculation/1';'Back calculation/1','Accumulate/1'; ...
        'Command/1','Integral gain/1';'Integral gain/1','Accumulate/2'; ...
        'Accumulate/1','Hidden state/1';'Hidden state/1','Accumulate/3'; ...
        'Hidden state/1','PI output/2';'Hidden state/1','memory/1'; ...
        'Command/1','request/1';'Limit/1','clipped/1'};
    for k = 1:size(links,1)
        add_line(m,links{k,1},links{k,2},'autorouting','on');
    end
end
