% AS-005A. Conditional sensitivity of the integral-gain estimate in AS-004.
% Synthetic measurement noise only. No actuator or controller is connected.
noiseDiagnostic(fullfile(fileparts(fileparts(mfilename('fullpath'))),'results'));

function noiseDiagnostic(folder)
    opts = detectImportOptions(fullfile(folder,'pilot_traces.csv'));
    opts.SelectedVariableNames = {'time_ms','request_A','torque_A'};
    logged = readtable(fullfile(folder,'pilot_traces.csv'),opts);
    first = find(logged.time_ms==0);
    assert(numel(first)==3 && height(logged)==603);
    stream = RandStream('mt19937ar','Seed',151205);
    a = 0.75;              % Fix the true pole to isolate measurement noise.
    target = 0.02;         % Only used for validation and scoring.
    nDraws = 2048;
    levels = [0 0.0001 0.001 0.005];
    lengths = [2 20];
    metrics = zeros(numel(first)*numel(levels)*numel(lengths),10);
    row = 0;
    for p = 1:numel(first)
        sample = logged(first(p)+(50:70),:);
        r = sample.request_A(1);
        assert(isequal(sample.time_ms,(50:70)') && r<0 && all(sample.request_A==r));
        y = sample.torque_A;
        clean = (y(2:end)-a*y(1:end-1))/(1-a);
        assert(all(abs(clean)<1) && max(abs(diff(clean)-r*target))<1e-11);
        draws = randn(stream,21,nDraws);
        for sigma = levels
            Y = y+sigma*draws; % same standardized noise for all comparisons
            U = (Y(2:end,:)-a*Y(1:end-1,:))/(1-a);
            for n = lengths
                t = (0:n-1)';
                w = (t-mean(t))/sum((t-mean(t)).^2)/r;
                ki = w'*U(1:n,:);
                % Exact linear noise amplification, including shared samples.
                coeff = ([0; w]-a*[w; 0])/(1-a);
                gain = norm(coeff);
                assert(abs(rms(ki-target)-gain*sigma)<0.1*gain*sigma+1e-11);
                row = row+1;
                metrics(row,:) = [p sigma n nDraws gain sigma*gain mean(ki) ...
                    rms(ki-target) sum(ki<0) sum(abs(ki-target)>target/2)];
            end
        end
    end
    result = array2table(metrics,'VariableNames',{'pair','sigma','updates', ...
        'draws','noise_gain','predicted_sd','mean_ki','rmse_ki','negative_count','over_half_error_count'});
    assert(row==height(result) && all(isfinite(metrics),'all'));
    disp(result(result.sigma==0.001,:));
    writetable(result,fullfile(folder,'pilot_noise.csv'));
end
