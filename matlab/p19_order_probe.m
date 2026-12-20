function [points,worst,current] = p19_order_probe()
%P19_ORDER_PROBE Synthetic continuous-time sensitivities, without device I/O.
% From the repository root, addpath("matlab") and call
% [points,worst,current] = p19_order_probe(). Each output supports writetable.
% A unit sinusoidal torque applied to the reflected rotor defines phasor gains.
% Use the engaged, zero-gap, viscous-only P19 mechanics. No controller, load
% disturbance, sampling, friction memory or hardware identification is implied.
%
% Differences are magnitudes of COMPLEX differences against the two-inertia
% model, so they include phase. The two percentage columns normalize by the
% matching reference output magnitude. With no external load, tau = JL*s^2*q,
% so those percentages coincide. Twist is the drive-to-load angle difference.
% Report grid maxima, not continuous-frequency bounds. Phase uses [-180,180].

loads = .006*[.55 1 1.45];  % P11 family endpoints and nominal, in kg m^2.
models = ["two" "rigid" "three10" "three30"];
orders = [2 1 3 3];
split = [0 0 .10 .30];     % Fraction of the original reflected drive inertia.
drive = 1;                 % N m peak for all models, including the rigid case.
hz = (2:.25:450).';        % No DC inversion of a free mechanical system.
show = ismember(hz,[2 5 10 17 20 40 60 75 80 100 125 160 210 300 420 450]);
band = repmat("low",size(hz));
band(hz >= 20) = "mid";
band(hz >= 100) = "high";
details = cell(numel(loads),numel(models));
peaks = cell(numel(loads),numel(models)-1);
for j = 1:numel(loads)
    for m = 1:numel(models)
        [response,modes] = mechanics(loads(j),orders(m),split(m),drive,hz);
        if m == 1
            reference = response;
        end
        delta = abs(response-reference);
        percent = 100*delta(:,1:2)./abs(reference(:,1:2));
        assert(max(abs(percent(:,1)-percent(:,2))) < 1e-6, ...
            "Load angle and torque ratios violate the free-load identity.");
        meta = table(models(m),loads(j),split(m),drive,modes(1),modes(2), ...
            modes(3),modes(4),'VariableNames',{'model','JL_kgm2','split', ...
            'input_nm','undamped1_hz','undamped2_hz','osc1_hz','osc2_hz'});
        sample = response(show,:);
        values = table(band(show),hz(show),abs(sample(:,1)), ...
            rad2deg(angle(sample(:,1))),abs(sample(:,2)), ...
            rad2deg(angle(sample(:,2))),abs(sample(:,3)),delta(show,1), ...
            delta(show,2),delta(show,3),percent(show,1),percent(show,2), ...
            rad2deg(angle(sample(:,1)./reference(show,1))), ...
            'VariableNames',{'band','hz','q_rad','q_phase_deg','tau_nm', ...
            'tau_phase_deg','twist_rad','dq_rad','dtau_nm','dtwist_rad', ...
            'dq_pct','dtau_pct','q_phase_delta_deg'});
        details{j,m} = [meta(ones(height(values),1),:),values];
        if m > 1
            bounds = bandPeaks(band,hz,delta,percent);
            peaks{j,m-1} = [meta(ones(height(bounds),1),:),bounds];
        end
    end
end
points = vertcat(details{:});
worst = vertcat(peaks{:});
current = currentLoop(hz(show));
end

function [response,modes] = mechanics(JL,order,split,drive,hz)
J = .0008766;
stiffness = 160;
damping = .28;
drag = .012;
switch order
    case 1
        masses = J+JL;
    case 2
        masses = [J JL];
    case 3
        masses = [(1-split)*J split*J JL];
end
assert(all(masses > 0) && abs(sum(masses)-(J+JL)) < 1e-15);
M = diag(masses);
K = zeros(order);
C = zeros(order);
if order > 1
    % Equal Kelvin-Voigt links in series. Their summed static compliance
    % and its first derivative in s match the two-inertia link exactly.
    incidence = diff(eye(order),1,1);
    k = (order-1)*stiffness;
    c = (order-1)*damping;
    assert(abs((order-1)/k-1/stiffness) < 1e-15);
    assert(abs((order-1)*c/k^2-damping/stiffness^2) < 1e-15);
    K = k*(incidence.'*incidence);
    C = c*(incidence.'*incidence);
end
C(1,1) = C(1,1)+drag;

% Omit the zero-frequency rigid mode. Undamped elastic frequencies do not
% imply oscillatory poles or resonance peaks. NaN denotes an absent mode.
lambda = sort(eig(K,M));
elastic = sqrt(lambda(2:end))/(2*pi);
poles = eig([zeros(order),eye(order);-(M\K),-(M\C)]);
assert(max(real(poles)) < 1e-6 && all(elastic > 0,"all"));
oscillatory = sort(imag(poles(imag(poles) > 1e-6)))/(2*pi);
modes = [elastic(:).',nan(1,2-numel(elastic)), ...
    oscillatory(:).',nan(1,2-numel(oscillatory))];

% Solve (s^2 M + s C + K) theta = [drive,0,...]' for each harmonic.
s = 2i*pi*hz;
torque = zeros(order,1);
torque(1) = drive;
theta = complex(zeros(numel(hz),order));
for r = 1:numel(hz)
    theta(r,:) = ((s(r)^2*M+s(r)*C+K)\torque).';
end
q = theta(:,end);
if order == 1
    % The constraint reaction is the torque left after accelerating the
    % original drive inertia and overcoming its viscous drag.
    tau = drive-(J*s.^2+drag*s).*q;
else
    tau = (k+c*s).*(theta(:,end-1)-q);
end
assert(max(abs(tau-JL*s.^2.*q)) < 1e-9*drive,"Inconsistent load balance.");
assert(max(abs((theta*masses.').*s.^2+drag*s.*theta(:,1)-drive)) ...
    < 1e-9*drive,"Inconsistent total momentum balance.");
response = [q,tau,theta(:,1)-q];
assert(all(isfinite(response),"all"));
end

function peaks = bandPeaks(band,hz,delta,percent)
names = ["low";"mid";"high"];
values = zeros(numel(names),12);
for r = 1:numel(names)
    use = band == names(r);
    f = hz(use);
    [v,index] = max([delta(use,:),percent(use,:)],[],1);
    values(r,:) = [f(1),f(end),v,reshape(f(index),1,[])];
end
peaks = [table(names,'VariableNames',{'band'}),array2table(values, ...
    'VariableNames',{'first_hz','last_hz','max_dq_rad','max_dtau_nm', ...
    'max_dtwist_rad','max_dq_pct','max_dtau_pct','at_dq_hz','at_dtau_hz', ...
    'at_dtwist_hz','at_dq_pct_hz','at_dtau_pct_hz'})];
end

function result = currentLoop(hz)
% Separate unit-gain current-command responses. With fixed mechanics and
% constant torque gain the same complex ratio applies to both load outputs.
% Match DC gain and DC group delay only. The -3 dB bandwidths differ.
s = 2i*pi*hz;
t1 = 1/(2*pi*210);
t2 = 1/(2*pi*420);
assert(abs(t1-2*t2) < 1e-15);
one = 1./(1+s*t1);
two = 1./(1+s*t2).^2;
result = table(hz,repmat(1e3*t1,size(hz)),abs(one),abs(two), ...
    rad2deg(angle(one)),rad2deg(angle(two)),abs(two-one), ...
    100*abs(two-one)./abs(one),rad2deg(angle(two./one)), ...
    'VariableNames',{'hz','dc_delay_ms','gain_210','gain_420x2', ...
    'phase_210_deg','phase_420x2_deg','delta_gain_complex', ...
    'delta_pct','phase_delta_deg'});
end
