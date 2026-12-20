function out = p20_pwm_probe()
%P20_PWM_PROBE Fixed-speed, open-loop L4 inverter check in simulation.
% From the repository root, addpath("matlab"), then out = p20_pwm_probe().
% Each row supports writetable. The scales from docs/07 assume a lossless
% gear and amplitude-invariant dq currents. They do not specify hardware limits.
%
% The fixed voltage would produce (0,iq_design_A) with continuous rotation
% and no clipping. Compare its clipped dq equilibrium with a stationary-frame
% voltage held for each carrier period at the midpoint angle. Compare that
% hold with an ideal two-level bridge using the same SVPWM duties. Midpoint
% angles are known at prescribed speed. No PI, load, dead time or DC sag.
% Agreement of period means cannot validate instantaneous current, copper
% loss, the coupled controller, or a physical drive.

% [DC bus V, equivalent output rpm, signed q-axis design current A].
% Mirror each nonzero excitation, including regeneration and saturation.
base = [24 0 5; 48 0 5; 24 100 5; 24 100 -5; 24 300 5; 48 300 5; 48 600 5];
cases = [24 0 0; base; base.*[1 -1 -1]];
rows = arrayfun(@(k) probe(cases(k,1),cases(k,2),cases(k,3)), ...
    (1:size(cases,1)).');
out = struct2table(rows);

% For theta(0) = 0 the mirrored waveforms exchange phases b and c.
forward = 1+(1:size(base,1)).';
reverse = forward+size(base,1);
current = out.pwm_id_A + 1i*out.pwm_iq_A;
gap = abs(current(forward)-conj(current(reverse)));
out.mirror_mean_gap_A = [abs(current(1)); gap; gap];
% These absolute tolerances test numerical consistency only. Keep the actual
% switching, voltage-limit and sample-hold effects even when every test passes.
out.numerics_ok = out.duty_min >= -1e-12 & out.duty_max <= 1+1e-12 & ...
    out.volt_second_error_V <= 1e-10 & out.transform_error_A <= 1e-10 & ...
    out.power_error_W <= 1e-9 & out.balance_error_W <= 1e-4 & ...
    out.rk4_refine_A <= 1e-5 & out.rk4_exact_A <= 1e-5 & ...
    out.mean_refine_A <= 1e-6 & out.mirror_mean_gap_A <= 1e-9;
end

function r = probe(bus,rpm,iq)
R = .2975;
L = 338e-6;
polePairs = 14;
gear = 6;
psi = .5994/(1.5*polePairs*gear);
omega = rpm*(2*pi/60)*gear*polePairs;
Ts = 1/16000;
warm = 256;                    % 16 ms, about 14 electrical time constants
scored = 800;                  % 50 ms, integer electrical cycles at each rpm
period = (0:warm+scored-1).';
Z = R+1i*omega*L;
emf = 1i*omega*psi;
request = Z*(1i*iq)+emf;       % dq phasors use d + j*q
limit = bus/sqrt(3);
voltage = request*limit/max(limit,abs(request));
equilibrium = (voltage-emf)/Z;
held = voltage*exp(1i*omega*Ts*(period+.5));
abc = phases(held);
duty = .5+(abc-.5*(max(abc,[],2)+min(abc,[],2)))/bus;

% A centered high pulse in each leg gives at most seven constant intervals.
% Keep zero-duration ties and weight by physical duration, never edge count.
on = min(1,max(0,duty));
edge = sort([zeros(size(period)),(1-on)/2,(1+on)/2,ones(size(period))],2);
left = reshape(edge(:,1:7).',[],1);
width = reshape(diff(edge,1,2).',[],1);
rails = bus*(abs(left+width/2-.5) < repelem(on,7,1)/2);
switched = clarke(rails-mean(rails,2));   % floating star point
average = repelem(held,7,1);

% With isotropic L, x = i_alpha_beta + (emf/Z)*exp(j*theta) obeys
% L*dx/dt = v_alpha_beta - R*x between edges. Both start at equilibrium.
% Columns 1,2 propagate the analytical PWM and hold. Columns 3,4 use RK4
% on the same transformed PWM equation with one and two steps per interval.
z = -R/L*Ts*width;
rk = @(u) 1+u.*(1+u.*(.5+u.*(1/6+u/24)));
decay = [exp(z),exp(z),rk(z),rk(z/2).^2];
drive = (1-decay).*[switched,average,switched,switched]/R;
x = complex(zeros(numel(width)+1,4));
x(1,:) = equilibrium+emf/Z;
for k = 1:numel(width)
    x(k+1,:) = decay(k,:).*x(k,:)+drive(k,:);
end

% Integrate dq means and power on exact trajectories with composite Simpson.
% The refinement check compares four with eight panels per switch interval.
node = (0:8)/8;
rot = exp(1i*omega*Ts*(repelem(period,7,1)+left+width.*node));
dec = exp(z.*node);
isw = x(1:end-1,1).*dec+(switched/R).*(1-dec)-(emf/Z)*rot;
iav = x(1:end-1,2).*dec+(average/R).*(1-dec)-(emf/Z)*rot;
dq = isw.*conj(rot);
diffDQ = (isw-iav).*conj(rot);
cycle = @(v) sum(reshape(width.*v,7,[]),1).';
fine = @(v) cycle(v*([1 4 2 4 2 4 2 4 1].'/24));
coarse = cycle(dq(:,1:2:end)*([1 4 2 4 1].'/12));
pwm = fine(dq);
delta = fine(diffDQ);
holdMean = pwm-delta;
keep = warm+(1:scored);
rmsAbs = @(v) sqrt(mean(abs(v(keep)).^2));

% Check DC rail power against the 3/2 dq identity, then independently
% balance net energy against the change in magnetic storage each period.
iph = phases(isw(:));
dc = reshape(sum(repmat(rails,numel(node),1).*iph,2),size(isw));
ac = 1.5*real((switched.*conj(rot)).*conj(dq));
loss = 1.5*R*abs(dq).^2;
mechanical = 1.5*omega*psi*imag(dq);
storage = .75*L*(abs(dq(7:7:end,end)).^2-abs(dq(1:7:end,1)).^2)/Ts;
balance = fine(dc-loss-mechanical)-storage;

r.bus_V = bus;
r.output_rpm = rpm;
r.iq_design_A = iq;
r.request_V = abs(request);
r.applied_V = abs(voltage);
r.limited = abs(request)>limit;
r.dq_id_A = real(equilibrium);
r.dq_iq_A = imag(equilibrium);
r.pwm_id_A = mean(real(pwm(keep)));
r.pwm_iq_A = mean(imag(pwm(keep)));
% RMS norms of per-period means. Ripple removes the mean PWM-minus-hold
% difference in each period, so a DC offset cannot count as ripple.
r.hold_vs_dq_mean_rms_A = rmsAbs(holdMean-equilibrium);
r.pwm_vs_hold_mean_rms_A = rmsAbs(delta);
r.pwm_vs_dq_mean_rms_A = rmsAbs(pwm-equilibrium);
r.pwm_target_rms_A = rmsAbs(pwm-1i*iq);
ripple2 = fine(abs(diffDQ-repelem(delta,7,1)).^2);
r.ripple_rms_A = sqrt(mean(ripple2(keep)));
dcMean = fine(dc);
extraLoss = fine(loss-1.5*R*abs(iav).^2);
r.dc_mean_W = mean(dcMean(keep));
r.extra_copper_W = mean(extraLoss(keep));

% Audit all periods including warmup. Voltage residual is volt-seconds/Ts.
r.duty_min = min(duty,[],'all');
r.duty_max = max(duty,[],'all');
r.volt_second_error_V = max(abs(cycle(switched)-held));
r.transform_error_A = max(abs(clarke(iph).*conj(rot(:))-dq(:)));
r.power_error_W = max(abs(dc-ac),[],'all');
r.balance_error_W = max(abs(balance));
r.rk4_refine_A = max(abs(x(:,3)-x(:,4)));
r.rk4_exact_A = max(abs(x(:,4)-x(:,1)));
r.mean_refine_A = max(abs(pwm-coarse));
end

function abc = phases(ab)
a = real(ab);
b = sqrt(3)*imag(ab)/2;
abc = [a,-a/2+b,-a/2-b];
end

function ab = clarke(abc)
ab = (2*abc(:,1)-abc(:,2)-abc(:,3))/3+1i*(abc(:,2)-abc(:,3))/sqrt(3);
end
