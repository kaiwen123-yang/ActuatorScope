function report = p19_bench_check(fixture, diagnostic)
%P19_BENCH_CHECK Replay a synthetic single-axis MAT fixture in double precision.
% From the repository root, addpath("matlab") and call p19_bench_check(path).
% Each history has 240 ticks. Each branch starts from the computed cut state
% and runs for 200 ticks with the same external load sequence as its siblings.
if nargin < 2
    diagnostic = false;
end
rksteps = 0;
feedbackStep = 0;
if isfolder(fixture)
    data = load(fullfile(fixture,"labels.mat"),"params","mech","external","cut","terminal","h","y","key");
    inputs = load(fullfile(fixture,"inputs.mat"),"u","plan","gain","ref","key");
    assert(isequal(data.key,inputs.key),"Input and label groups differ.")
    if ismember("rksteps",string(who('-file',fullfile(fixture,"labels.mat"))))
        solver = load(fullfile(fixture,"labels.mat"),"rksteps");
        setting = load(fullfile(fixture,"inputs.mat"),"feedback_step");
        rksteps = double(solver.rksteps);
        feedbackStep = setting.feedback_step;
        assert(ismember(rksteps,[8 64]) && ismember(feedbackStep,[0 .0001]))
    end
    data.u = inputs.u;
    data.plan = inputs.plan;
    data.gain = inputs.gain;
    data.ref = inputs.ref;
else
    data = load(fixture,"u","plan","gain","params","mech","external", ...
        "cut","terminal","h","y","ref");
end
n = size(data.u,1);
k = size(data.gain,2);
assert(n > 0 && k > 0,"The fixture needs at least one history and one branch.");
shapes = struct("u",[n 240],"plan",[n k 200],"gain",[n k], ...
    "params",[n 16],"mech",[n 4],"external",[n 440], ...
    "cut",[n 19],"terminal",[n k 19],"h",[n 240 6], ...
    "y",[n k 200 6],"ref",[n 200]);
for name = string(fieldnames(shapes)).'
    x = data.(name);
    assert(isa(x,"double") && isreal(x) && isequal(size(x),shapes.(name)) ...
        && all(isfinite(x),"all"),"Invalid fixture field %s.",name);
end
assert(all(ismember(data.params(:,8),1:4)),"Invalid FIFO delay.");
assert(~any(data.params(:,9) == 2 & data.params(:,10) == 1), ...
    "Reserved servo and anti-windup combination.");
assert(all(ismember(data.mech(:,3),0:3)),"Invalid friction mode.");

initial = zeros(n,19);
initial(:,[1 3 7 11:19]) = repmat(data.u(:,1),1,12);
[cut,hError] = replay(initial,data.params,data.mech,data.u,zeros(n,1), ...
    data.external(:,1:240),data.h,rksteps,feedbackStep);
% MATLAB packs all n histories of branch 1 first, then those of branch 2.
parent = repmat((1:n).',k,1);
[terminal,yError,q,peakRow] = replay(cut(parent,:),data.params(parent,:), ...
    data.mech(parent,:),reshape(data.plan,n*k,200),data.gain(:), ...
    data.external(parent,241:440),reshape(data.y,n*k,200,6),rksteps,feedbackStep);

channels = {'a_pre','q_pre','iq_pre','shaft_pre','q_post','w_post'};
report.histories = n;
report.branches = k;
report.trajectories = n*k;
report.segments = n+n*k;
report.history = cell2struct(num2cell(hError),channels,2);
report.future = cell2struct(num2cell(yError),channels,2);
report.max_history_abs = max(hError);
report.max_future_abs = max(yError);
report.max_cut_abs = max(abs(cut-data.cut),[],"all");
report.max_terminal_abs = max(abs(terminal-reshape(data.terminal,n*k,19)),[],"all");
report.max_abs = max([hError,yError,report.max_cut_abs,report.max_terminal_abs]);
report.passed = report.max_abs < 2e-8;
report.failed_branches = nnz(peakRow >= 2e-8);
[~,worst] = max(peakRow);
report.row = mod(worst-1,n)+1;
report.branch = floor((worst-1)/n)+1;
assert(diagnostic || report.passed, ...
    "Replay error exceeds tolerance (history %.4g, cut %.4g, future %.4g, terminal %.4g).", ...
    report.max_history_abs,report.max_cut_abs,report.max_future_abs,report.max_terminal_abs);

% A switch costs the extra reference RMSE of the branch chosen by MATLAB.
ref = reshape(data.ref,n,1,200);
predicted = sqrt(mean((reshape(q,n,k,200)-ref).^2,3));
actual = sqrt(mean((data.y(:,:,:,5)-ref).^2,3));
[predictedBest,chosen] = min(predicted,[],2);
[actualBest,optimal] = min(actual,[],2);
regret = actual(sub2ind([n k],(1:n).',chosen))-actualBest;
report.max_rmse_diff_rad = max(abs(predicted-actual),[],"all");
report.max_best_rmse_diff_rad = max(abs(predictedBest-actualBest));
report.raw_changed = nnz(chosen ~= optimal);
report.tie_tol_rad = 1e-12;
report.changed = nnz(regret > report.tie_tol_rad);
report.max_regret_rad = max(regret);
assert(diagnostic || report.changed == 0,"Changed %d choices beyond ties. Max regret %.4g rad.", ...
    report.changed,report.max_regret_rad);
end

function [s,peak,qout,peakRow] = replay(s,p,mech,plan,gain,external,expected,rksteps,feedbackStep)
% Vectorize the rows. Keep the time loop causal, including the command FIFO.
[rows,ticks] = size(plan);
peak = zeros(1,6);
peakRow = zeros(rows,1);
qout = zeros(rows,ticks);
a = s(:,1); v = s(:,2); q = s(:,3); w = s(:,4);
iq = s(:,5); z = s(:,6); pos = s(:,7); speed = s(:,8);
heat = s(:,9); mem = s(:,10);
delayed = sub2ind(size(s),(1:rows).',11+p(:,8));
feedback = gain ~= 0;
cascade = p(:,9) == 2;
integrate = p(:,9) ~= 0;
back = integrate & p(:,10) == 0;
clamp = integrate & p(:,10) == 2;
gap = p(:,7) > 0;
g = ones(rows,1);
smooth = mech(:,3) == 1;
viscous = mech(:,3) == 2;
wear = mech(:,3) == 3;
dynamic = mech(:,3) == 0 | wear;
dt = .00025;
alpha = 1-exp(-2*pi*p(:,6)*dt);
for t = 1:ticks
    u = plan(:,t);
    if mod(t-1,17) == 0
        seen = s(:,16);
        if feedbackStep>0
            seen = round(seen*1e4)*feedbackStep;
        end
        command = clip(u+gain.*(u-seen),.34);
        s(feedback,17) = command(feedback);
    end
    u(feedback) = s(feedback,17);
    eff = s(delayed);
    s(:,13:15) = s(:,12:14);
    s(:,12) = u;
    s(:,11) = s(:,11)+p(:,11).*(eff-s(:,11));
    target = clip((s(:,11)-pos)*1000,p(:,12));
    speed = speed+clip(target-speed,.001*p(:,13));
    pos = pos+.001*speed;

    err = pos-a;
    inner = clip(p(:,1)./p(:,2).*err,7)-v;
    raw = p(:,1).*err-p(:,2).*v;
    raw(cascade) = p(cascade,2).*inner(cascade);
    raw(integrate) = raw(integrate)+z(integrate);
    limit = p(:,4).*max(.6,1-p(:,15).*heat);
    sat = clip(raw,limit);
    dz = p(:,3).*err;
    dz(cascade) = p(cascade,3)*.031.*inner(cascade);
    dz(back) = dz(back)+18*(sat(back)-raw(back));
    dz(~integrate | (p(:,10) == 1 & dz.*(raw-sat) > 0)) = 0;
    z = z+.001*dz;
    z(clamp) = clip(z(clamp),.25*limit(clamp));
    s(:,18:19) = s(:,[16 18]);
    s(:,16) = a;

    pre = [a,q,iq];
    if rksteps>0
        [a,v,q,w,iq,heat,mem,shaftPre] = p19_rkstep( ...
            a,v,q,w,iq,heat,mem,p,mech,sat,external(:,t),rksteps);
    else
        for step = 1:4
            iq = iq+alpha.*(sat/.5994-iq);
            g(gap) = tanh((a(gap)-q(gap))./p(gap,7));
            shaft = mech(:,1).*(a-q-p(:,7).*g)+mech(:,2).*g.*g.*(v-w);
            if step == 1
                shaftPre = shaft;
            end
            cap = p(:,16).*(.08+.045*exp(-v.*v/.0144)).*(1+p(:,14).*(2*(v>=0)-1));
            cap(wear) = cap(wear).*max(.5,1-mech(wear,4).*min(1,abs(v(wear))/3));
            mem(dynamic) = (mem(dynamic)+dt*14*v(dynamic))./ ...
                (1+dt*14*abs(v(dynamic))./cap(dynamic));
            mem(smooth) = cap(smooth).*tanh(v(smooth)/.03);
            mem(viscous) = 0;
            v = v+dt*(.5994*iq-shaft-mem-.012*v)/.0008766;
            % Positive shaft torque drives the load. Positive external torque
            % opposes that direction and stays fixed for all four substeps.
            w = w+dt*(shaft-external(:,t))./p(:,5);
            a = a+dt*v;
            q = q+dt*w;
            heat = heat+dt*(.2975*iq.*iq-.45*heat)/12;
        end
    end
    qout(:,t) = q;
    trace = [pre,shaftPre,q,w];
    assert(all(isfinite(trace),"all"),"Nonfinite replay at tick %d.",t);
    delta = abs(trace-reshape(expected(:,t,:),rows,6));
    peak = max(peak,max(delta,[],1));
    peakRow = max(peakRow,max(delta,[],2));
end
s(:,1:10) = [a,v,q,w,iq,z,pos,speed,heat,mem];
assert(all(isfinite(s),"all"),"Nonfinite replay state.");
end

function y = clip(x,b)
y = min(max(x,-b),b);
end
