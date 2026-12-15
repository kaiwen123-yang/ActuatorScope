"""AS-009MP. A common mismatched model and a differentiable regularized history solve."""
import jax
import jax.numpy as j
import joint_dynamics as d

SIZE = 15


def loads(a,v,q,w,f,mu,c):
    # Four odd basis functions; positive and negative coefficients are allowed.
    # This decoder never sees the source name or its actual constitutive law.
    fr, gap = d.forces(a,v,q,w,f,mu)
    twist = a-q
    g = j.tanh(twist/.0006)
    gap += (32.*(twist-.0006*g)*c[0] + .07*(v-w)*g*g*c[1] +
            .04*j.tanh(twist/.001)*c[2])
    fr += .035*j.tanh(v/.07)*c[3]
    return fr,gap


def step(x,u,M,mu,c):
    a,v,q,w,_,_,_,outer,mem = x
    e = u-a
    raw = 28*e-.65*v+outer
    bounded = j.clip(raw,-2.835,2.835)
    def predict(pos):
        fr,gap = loads(*pos,mem,mu,c)
        return M @ j.concatenate((x[:7],j.stack([bounded/.5994,fr,gap])))
    half = .5*(predict(x[:4])[:4]+x[:4])
    fric = d.friction_step(half[1],mem,mu,d.DT)
    new = outer+d.DT*(85*e+18*(bounded-raw))
    return j.concatenate((predict(half), j.stack([new,fric])))


def history(z,h):
    initial,theta=d.decode(z[:11],h)
    M=d.transition(theta[0],theta[2])
    def advance(x,u):
        return step(x,u,M,theta[1],z[11:]), x[j.array([0,5])]
    end,pred=jax.lax.scan(advance,initial,h[d.START-1:-1,0])
    obs=h[d.START:]
    tick=j.arange(len(obs))-j.rint(1000*obs[:,3]).astype(int)
    keep=(tick>=0)&(obs[:,4]==0)
    r=(pred[j.maximum(0,tick)]-obs[:,j.array([1,5])])/j.array([.0006,.08])
    return j.where(keep[:,None],r,0.).ravel(),end,M,theta


def forecast(z,h,p):
    r,x,M,theta=history(z,h)
    a,v,q,w,_,sensor,_,outer,mem=x
    gap=loads(a,v,q,w,mem,theta[1],z[11:])[1]
    shaft=160*(a-q)+.28*(v-w)-gap
    state=j.concatenate([j.stack([q,w,sensor,outer,shaft]),theta])
    def branch(u):
        def advance(x,command):
            nxt=step(x,command,M,theta[1],z[11:])
            return nxt,nxt[2]
        return jax.lax.scan(advance,x,j.concatenate((h[-1:,0],u[:-1])))[1]
    return jax.vmap(branch)(p),state,r


def residual(z,h):
    return history(z,h)[0]


def linearize(z,h):
    r=residual(z,h)
    J=jax.jacfwd(residual)(z,h)
    return r,J


def confidence(r,J):
    # Partial information left after allowing the other columns to compensate.
    # Ridge stabilizes the conditional Gram matrix. This is not a probability.
    G=J.T@(jax.lax.rsqrt(1.+(r/3)**2)[:,None]*J)
    H=G+.01*j.eye(SIZE)
    unique=j.maximum(0.,1./j.maximum(1e-9,j.diag(j.linalg.inv(H)))-.01)
    return unique/(unique+1.),j.log1p(unique),j.log1p(j.diag(G))


def solve(z,r,J,center,precision,reg,damping,active):
    A=J*active[None,:]
    w=jax.lax.rsqrt(1.+(r/3)**2)*precision
    AT=A.T*w
    H=AT@A+j.diag(reg+damping)
    grad=(AT@r+reg*(z-center))*active
    inc=j.linalg.solve(H,grad)
    updated=(z-1.8*j.tanh(inc/1.8))*active
    return j.concatenate([d.clamp(updated[:11]),j.clip(updated[11:],-1.5,1.5)])


def fixed(z,h,wide=True):
    r,J=linearize(z,h)
    active=j.ones(SIZE).at[11:].set(float(wide))
    return solve(z,r,J,j.zeros(SIZE),j.ones(96),j.full(SIZE,.5),j.full(SIZE,.75),active)


def prepare(h):
    # All methods use the same cold first step. The networks only modulate
    # the second normal equation. r and J here depend on measurements only.
    z0=j.zeros(d.D)
    z=j.pad(d.refine(z0,h,1),(0,4))
    r,J=linearize(z,h)
    info,log_unique,log_total=confidence(r,J)
    return z,r,J,info,log_unique,log_total


def analytic(h):
    z=prepare(h)[0]
    results=[]
    for wide in (False,True):
        solve_more=lambda a,_:(fixed(a,h,wide),None)
        two=fixed(z,h,wide)
        six=jax.lax.scan(solve_more,two,None,length=4)[0]
        results.extend([two,six])
    return j.stack(results)
