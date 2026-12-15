% AS-004. Identify three coefficients from A, then replay B autonomously.
% No hidden state, pre-clipped drive, beta labels, or B outputs enter fitting.
fitPilot(fullfile(fileparts(fileparts(mfilename('fullpath'))),'results'));

function fitPilot(folder)
    file = fullfile(folder,'pilot_traces.csv');
    opts = detectImportOptions(file);
    opts.SelectedVariableNames = {'time_ms','request_A','request_B','torque_A','torque_B'};
    data = readtable(file,opts);
    first = find(data.time_ms == 0);
    assert(numel(first)==3 && height(data)==603);
    report = zeros(numel(first),10);
    for j = 1:numel(first)
        s = data(first(j)+(0:200),:);
        assert(isequal(s.time_ms,(0:200)'));
        % Only A samples 0..52 ms used. Initial states zero and Kp=1 known.
        [pole,ki,beta,nPre,nPost] = fitA(s.request_A(1:53),s.torque_A(1:53));
        pred = generate(s.request_B,pole,ki,beta);
        noBack = generate(s.request_B,pole,ki,0);
        % Score after generation: no measured B values used to update states.
        test = s.time_ms>50;
        err = norm(pred(test)-s.torque_B(test))/sqrt(nnz(test));
        errNoBack = norm(noBack(test)-s.torque_B(test))/sqrt(nnz(test));
        crossing = @(y,tol) s.time_ms(find(test & y<=tol,1))-50;
        strict = abs(crossing(pred,0)-crossing(s.torque_B,0));
        tolerant = abs(crossing(pred,1e-10)-crossing(s.torque_B,1e-10));
        if strict>0
            at = find(test & s.torque_B<=0,1);
            fprintf('Pair %d first nonpositive sample: reference %.5g prediction %.5g\n', ...
                j,s.torque_B(at),pred(at));
            assert(abs(pred(at))<1e-10 && abs(s.torque_B(at))<1e-10);
        end
        report(j,:) = [j pole ki beta nPre nPost err errNoBack ...
            strict tolerant];
    end
    result = array2table(report,'VariableNames',{'pair','lag_pole','integral_gain', ...
        'fitted_beta','pre_candidates','post_candidates','B_rmse', ...
        'B_rmse_without_backcalc','B_zero_error_ms','B_zero_error_tol_ms'});
    disp(result)
    assert(all(result.pre_candidates==401 & result.post_candidates==1));
    assert(all(result.B_rmse<1e-10 & result.B_zero_error_ms<=1));
    assert(all(result.B_zero_error_tol_ms==0));
    writetable(result,fullfile(folder,'pilot_fit.csv'));
end

function [a,ki,b,nPre,nPost] = fitA(r,y)
    % First input is saturated at +1 and y(0)=0. After reversal the first
    % two A samples must be strictly within the limits for this estimator.
    a = 1-y(2);
    assert(a>0 && a<1 && r(1)>1);
    v = (y(52:53)-a*y(51:52))/(1-a);
    assert(all(abs(v)<1) && r(51)~=0);
    ki = (v(2)-v(1))/r(51);
    grid = 0:0.0001:0.04;
    Y = generate(r,a,ki,grid);
    preError = max(abs(Y(1:51,:)-y(1:51)),[],1);
    postError = max(abs(Y-y),[],1);
    nPre = nnz(preError<1e-10);
    nPost = nnz(postError<1e-10);
    [~,idx] = min(postError);
    b = grid(idx);
end

function y = generate(r,a,ki,b)
    y = zeros(numel(r),numel(b));
    x = zeros(size(b));
    for k=1:numel(r)-1
        d = r(k)+x;
        u = max(-1,min(1,d));
        y(k+1,:) = a*y(k,:)+(1-a)*u;
        x = x+ki*r(k)+b.*(u-d);
    end
end
