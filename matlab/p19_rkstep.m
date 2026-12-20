function [a,v,q,w,iq,heat,mem,shaftPre] = p19_rkstep( ...
    a,v,q,w,iq,heat,mem,p,mech,sat,loadTorque,steps)
%P19_RKSTEP Integrate one synthetic servo tick with classical RK4.
% Each row is independent. The applied torque command and external load
% stay fixed for 1 ms. The discrete controller runs outside this function.
n = size(p,1);
assert(isequal(size(a),size(v),size(q),size(w),size(iq),size(heat), ...
    size(mem),size(sat),size(loadTorque),[n 1]) && size(mech,1) == n, ...
    "Each simulated row needs its own scalar states, command and load.");
assert(isscalar(steps) && isfinite(steps) && steps >= 1 && steps == fix(steps));
h = .001/double(steps);
half = h/2;
sixth = h/6;
currentRef = sat/.5994;
bandwidth = 2*pi*p(:,6);
inertia = p(:,5);
spring = mech(:,1);
damping = mech(:,2);
gap = p(:,7);
engaged = gap <= 0;
denominator = gap;
denominator(engaged) = 1;

mode = mech(:,3);
dynamic = mode == 0 | mode == 3;
smooth = mode == 1;
viscous = mode == 2;
scale = p(dynamic,16);
asymmetry = p(dynamic,14);
drop = mech(dynamic,4);
drop(mode(dynamic) ~= 3) = 0;
smoothScale = p(smooth,16);
smoothAsymmetry = p(smooth,14);
for sub = 1:steps
    [dv1,dw1,di1,dt1,dm1,tau1] = rates(a,v,q,w,iq,heat,mem);
    if sub == 1
        shaftPre = tau1;
    end
    v2 = v+half*dv1;
    w2 = w+half*dw1;
    [dv2,dw2,di2,dt2,dm2] = rates(a+half*v,v2,q+half*w,w2, ...
        iq+half*di1,heat+half*dt1,mem+half*dm1);
    v3 = v+half*dv2;
    w3 = w+half*dw2;
    [dv3,dw3,di3,dt3,dm3] = rates(a+half*v2,v3,q+half*w2,w3, ...
        iq+half*di2,heat+half*dt2,mem+half*dm2);
    v4 = v+h*dv3;
    w4 = w+h*dw3;
    [dv4,dw4,di4,dt4,dm4] = rates(a+h*v3,v4,q+h*w3,w4, ...
        iq+h*di3,heat+h*dt3,mem+h*dm3);

    a = a+sixth*(v+2*v2+2*v3+v4);
    q = q+sixth*(w+2*w2+2*w3+w4);
    v = v+sixth*(dv1+2*dv2+2*dv3+dv4);
    w = w+sixth*(dw1+2*dw2+2*dw3+dw4);
    iq = iq+sixth*(di1+2*di2+2*di3+di4);
    heat = heat+sixth*(dt1+2*dt2+2*dt3+dt4);
    mem = mem+sixth*(dm1+2*dm2+2*dm3+dm4);
    % Memoryless rows store a diagnostic evaluated at the completed step.
    mem(smooth) = smoothTorque(v(smooth));
    mem(viscous) = 0;
end

    function [dv,dw,di,dtemp,dm,shaft] = rates( ...
            angle,speed,position,velocity,current,temperature,state)
        twist = angle-position;
        g = tanh(twist./denominator);
        g(engaged) = 1;
        shaft = spring.*(twist-gap.*g)+damping.*g.*g.*(speed-velocity);
        % Recompute directional asymmetry, wear and friction at each stage.
        speedDyn = speed(dynamic);
        cap = capacity(speedDyn,scale,asymmetry).* ...
            max(.5,1-drop.*min(1,abs(speedDyn)/3));
        dm = zeros(n,1);
        dm(dynamic) = 14*speedDyn-14*abs(speedDyn).*state(dynamic)./cap;
        friction = state;
        friction(smooth) = smoothTorque(speed(smooth));
        friction(viscous) = 0;
        dv = (.5994*current-shaft-friction-.012*speed)/.0008766;
        dw = (shaft-loadTorque)./inertia;
        di = bandwidth.*(currentRef-current);
        dtemp = (.2975*current.*current-.45*temperature)/12;
    end

    function torque = smoothTorque(speed)
        torque = capacity(speed,smoothScale,smoothAsymmetry).*tanh(speed/.03);
    end
end

function cap = capacity(speed,scale,asymmetry)
cap = scale.*(.08+.045*exp(-speed.*speed/.0144)).*(1+asymmetry.*(2*(speed>=0)-1));
end
