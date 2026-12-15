"""Differentiable single-axis observer and branch decoder. Simulation only.
JAX functions below operate on one history; the caller batches histories with vmap.
"""
import numpy as np
import jax
import jax.numpy as j

DT = .001
START = 72  # 552 ms within the 480..599 receive clock
D = 11
NAMES = ("q", "w", "iSense", "outer", "shaft", "ratio", "friction", "hz")


def discrete_table():
    """Pre-integrate linear subdynamics. Nonlinear terms are updated in step().
    State: a,v,q,w,i,sensor,current PI. Inputs: demand, friction, gap correction.
    Keep voltage constant within each of four current samples. Grid interpolation
    is differentiable inside each cell. The plant does not use this table.
    """
    ratio, hz = np.meshgrid(np.linspace(.35, 1.55, 61), np.arange(60., 401., 10.), indexing="ij")
    ratio, hz = ratio.ravel(), hz.ravel()
    eye = np.broadcast_to(np.eye(11), (len(hz), 11, 11)).copy()
    a,v,q,w,i,s,inner,demand,fr,offset,V = np.moveaxis(eye, 1, 0)
    K, L, R = .5994, .000338, .2975
    shaft = 160*(a-q)+.28*(v-w)-offset
    rate = np.zeros_like(eye)
    rate[:, :6] = np.stack((v, (K*i-fr-shaft)/.0008766, w,
                           shaft/(.006*ratio[:,None]), (V-R*i-K*v)/L, (i-s)/.00008), 1)
    step = rate * (DT/16)
    rk = eye + step @ (eye + step @ (eye/2 + step @ (eye/6 + step/24)))
    # Sampled PI uses pre-update integral and measured current, no voltage clipping.
    sample = eye.copy()
    err = (demand-s)*(2*np.pi*hz[:, None])
    sample[:, 10] = inner + L*err
    sample[:, 6] = inner + DT/4*R*err
    sub = rk @ rk
    cycle = (sub @ sub) @ sample
    half = cycle @ cycle
    return ((half @ half)[:, :7, :10]).reshape(61, 35, 7, 10).astype("f")


TABLE = discrete_table()


def transition(ratio, hz):
    x = j.clip((ratio-.35)*50, 0., 59.9999)
    y = j.clip((hz-60)*.1, 0., 33.9999)
    a, b = j.floor(x).astype(int), j.floor(y).astype(int)
    dx, dy = x-a, y-b
    t = j.asarray(TABLE)
    lo = t[a,b]*(1-dx) + t[a+1,b]*dx
    hi = t[a,b+1]*(1-dx) + t[a+1,b+1]*dx
    return lo*(1-dy) + hi*dy


def friction_step(v, memory, scale, dt):
    lim = scale*(.08+.045*j.exp(-j.square(v/.12)))
    speed = j.sqrt(v*v+1e-8)
    u = -14.*speed*dt/lim
    return memory*j.exp(u) + 14.*v*dt*j.expm1(u)/u


def forces(a, v, q, w, mem, mu):
    g = j.tanh((a-q)/.0006)
    fr = .012*mu*v + friction_step(v, mem, mu, .0005)
    gap = .096*g + .28*(1-g*g)*(v-w)
    return fr, gap


def step(x, command, matrix, mu):
    a,v,q,w,amp,s,inner,outer,mem = x
    e = command-a
    raw = 28*e - .65*v + outer
    torque = j.clip(raw, -2.835, 2.835)
    demand = torque/.5994
    fr, gap = forces(a, v, q, w, mem, mu)
    pre = matrix @ j.concatenate((x[:7], j.stack([demand, fr, gap])))
    mid = .5*(pre[:4]+x[:4])
    fr, gap = forces(*mid, mem, mu)
    nxt = matrix @ j.concatenate((x[:7], j.stack([demand, fr, gap])))
    f = friction_step(mid[1], mem, mu, DT)
    outer = outer + DT*(85*e+18*(torque-raw))
    return j.concatenate((nxt, j.stack([outer, f])))


def decode(z, h):
    # All anchors precede the preload. z is a dimensionless correction vector.
    before = h[START-8:START+1]
    a0, v0 = before[-1,1], j.mean(before[:,2])
    a = a0 + before[-1,3]*v0 + .002*z[0]
    v = v0 + .5*z[1]
    q = a - .001*z[2]
    w = v - .4*z[3]
    i = before[-1,5]+.2*z[4]
    outer, memory = .15*z[5], .08*z[6]
    inner = .5994*v+.2975*i+.35*z[7]
    x = j.stack([a,v,q,w,i,i,inner,outer,memory])
    ratio, mu, hz = .77+.27*z[8], 1.+.20*z[9], 210.+65.*z[10]
    return x, j.stack([ratio, mu, hz])


def clamp(z):
    lower = j.asarray([-3.]*8 + [-1.48,-2.3,-2.2])
    upper = j.asarray([3.]*8 + [2.8,3.,2.8])
    return j.clip(z,lower,upper)


def history(z, h):
    initial, theta = decode(z, h)
    ratio, mu, hz = theta
    matrix = transition(ratio, hz)
    def advance(x, u):
        return step(x, u, matrix, mu), j.stack((x[0], x[5]))
    # At 552 the received command from 551 is applied. Stop at x(600).
    end, predicted = jax.lax.scan(advance, initial, h[START-1:-1,0])
    return end, predicted, theta, matrix


def residual(z, h):
    predicted = history(z,h)[1]
    part = h[START:]
    tick = j.arange(len(part))-j.rint(1000*part[:,3]).astype(int)
    keep = (tick>=0) & (part[:,4] == 0)
    observed = part[:, j.array([1,5])]
    r = (predicted[j.maximum(0,tick)]-observed)/j.asarray([.0006, .08])
    return j.where(keep[:,None], r, 0.).ravel()


def refine(z0, h, iterations=2):
    # Unroll the normal equations, including the Jacobian and robust weights.
    # The prior regularizes the solve; it is not another measurement.
    def one(z, _):
        r = residual(z,h)
        J = jax.jacfwd(residual)(z,h)
        w = jax.lax.rsqrt(1.+j.square(r/3.))
        JT = J.T*w
        H = JT @ J + 1.25*j.eye(D)
        g = JT @ r + .5*(z-z0)
        update = j.linalg.solve(H, g)
        return clamp(z-1.8*j.tanh(update/1.8)), None
    return jax.lax.scan(one, z0, None, length=iterations)[0]


def estimate(z, h, plans):
    x, _, theta, matrix = history(z,h)
    a,v,q,w,_,sensor,_,outer,_ = x
    g = j.tanh((a-q)/.0006)
    shaft = 160*(a-q-.0006*g)+.28*g*g*(v-w)
    state = j.concatenate([j.stack([q,w,sensor,outer,shaft]),theta])
    def branch(plan):
        requests = j.concatenate([h[-1:,0], plan[:-1]])
        def advance(x, u):
            x = step(x, u, matrix, theta[1])
            return x,x[2]
        return jax.lax.scan(advance,x,requests)[1]
    return jax.vmap(branch)(plans),state
