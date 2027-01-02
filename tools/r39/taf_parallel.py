"""Parallel execution with an identical optimizer, one reusable linear program and a per-stage packet boundary."""
from concurrent.futures import ThreadPoolExecutor
from mx_yadirect import bound
from taa_control import infer,network,posterior,front
from tae_information import (CUT,FIRST,OBSERVE,UPDATE,design,gradient,packets,driver,
          propose,information,geometry,step,np,model_vector)
from tae_control import impulses,restricted_baseline
from tq_control import recovery
from tn_solver import linprog,simulate,positions,optimize
from time import perf_counter

def fit(d,co,nets,pool,info):
    w=posterior(d,nets)
    u=w.mean.copy();u[7:]=0.
    f=[pool.submit(infer,d,co,None,k,u,1) for k in (0,2)]
    def forecast(f):
        obj=design(d,co,f.result(),2)
        v=obj["v"];eta=.0015/max(abs(v).max(),1.e-12)
        meta=[model_vector(d.geo,obj["z"]+a*eta*v,2,False)for a in (1.,-1.)]
        from tn_solver import controls
        B=controls(FIRST)
        left,right=[pool.submit(packets,p,co,d.cmd,d.goal,B)for p in meta]
        (a,A),(b,C)=left.result(),right.result()
        from dx_rate import TOL
        delta=(a-b)/(2.*eta*TOL);J=(A-C)/(2.*eta*TOL[:,None])
        return obj,2.*np.einsum("ij,ijk->k",delta,J)
    out=pool.submit(forecast,f[1])if info else None
    def one(ff):return geometry(d,ff.result()[0],co,FIRST)
    worlds=list(pool.map(one,f))
    return [q.result()for q in f],worlds,out

def first(d,co,nets,pool,choice):
    info=choice!="standard"
    start=perf_counter()
    b,worlds,grad=fit(d,co,nets,pool,info)
    t=perf_counter()
    if not info:
        delta,proof=optimize(d,co,worlds)
        return delta,b,1,np.array([t-start,perf_counter()-t,0.])
    # The LP involves no reward direction, so its objective, rows and upper bounds are common.
    fixed={}
    def cache(objective,A,b,**opts):
        if "solve" not in fixed:
            fixed.update(o=objective.copy(),A=A.copy(),b=b.copy(),solve=linprog(objective,A,b,**opts))
        assert np.array_equal(A,fixed["A"])and np.array_equal(objective,fixed["o"])and np.array_equal(b,fixed["b"])
        return fixed["solve"]
    law=bound(propose,step=bound(step,linprog=cache))
    u,proof=law(d,co,worlds,np.zeros(48),0.)
    state,g=grad.result()
    rnd=np.random.default_rng(95801).normal(size=48)
    active=(worlds[0]["B"][:OBSERVE]!=0.).any(0)
    rnd[~np.repeat(active,6)]=0.
    rnd-=g*(rnd@g)/max(1.e-12,g@g)
    def rank(delta):
        vals=[]
        for w in worlds:
            z=simulate(w["par"],co,d.cmd+delta,d.goal)
            assert abs(z["U"]-d.cmd-delta).max()<1.e-10
            vals.append(positions(d,z)-w["y"])
        v=np.stack(vals);gain=float(-v[:,0].max())
        ok=np.max(v[:,1:])<=1.e-7 and (gain>1.e-7 or not delta.any())
        return max(gain,0.)if ok else -np.inf
    def item(j,u):
        if j in (2,3,4):
            vec,weight=((g,1.5),(g,-1.5),(rnd,1.5))[j-2]
            y=law(d,co,worlds,vec,weight)[0]
        elif j==1:y=u
        elif j==5:y=.36*u
        else:y=0.*u
        # Use an independent task for the updated information matrix.
        a=pool.submit(information,d,co,state,d.cmd+y)
        return y,rank(y),a
    mid=perf_counter()
    plans=[pool.submit(item,j,u)for j in range(6)]
    items=[f.result()for f in plans]
    motions,progress,evals=zip(*items)
    scores=[r.result()[0] for r in evals]
    standard=int(np.argmax(progress))
    possible=[j for j,x in enumerate(progress) if x>=.8*progress[standard]and(x>0. or j==standard)]
    target=max(possible,key=lambda j:(scores[j],progress[j],-j))
    j=target if choice=="active" else standard
    return motions[j],b,j,np.array([t-start,mid-t,perf_counter()-mid])

def late(d,co,b,base,pool):
    def scene(j):
        p,_=infer(d,co,None,(0,2)[j],b[j][1]["z"],1)
        return p,geometry(d,p,co,UPDATE)
    raw=list(pool.map(scene,(0,1)))
    table={id(p):v for p,v in raw}
    op=bound(recovery,START=UPDATE,geometry=lambda obj,p,*a:table[id(p)])
    return op(d,base,co,[p for p,_ in raw])[0]
def check():
    from taa_control import context
    from tae_control import batch
    from tq_control import material,passage,later
    from mx_tnplan import SPEC
    nets=network()
    with ThreadPoolExecutor(max_workers=9)as pool:
        for i,h,den in ((0,0,2),(2,1,4),(9,0,4),(17,1,2)):
            r=4980011;case="fit"
            d,co=context(r,i,h,den,rep=0,case=case,cut=CUT)
            tr,pr,g=material(r,i,"brake",h,case)
            raw=batch(r,i,h,den,0,nets,case)
            for mode in ("active","tracking","standard"):
                u,b,j,parts=first(d,co,nets,pool,mode)
                data=passage(tr,pr,g,r,i,den,0,d.cmd+u,OBSERVE)
                upd=later(d,data,u)
                t=perf_counter()
                v=late(upd,co,b,d.cmd,pool)
                assert j==({"active":raw["choice"][1],"tracking":raw["choice"][0],"standard":1})[mode]
                gap=float(abs(u+v-raw["wire"][j*2+1]).max())
                assert gap<1.e-10
                print(i,mode,j,gap,np.round(parts*1.e3,2),round(1000*(perf_counter()-t),2))
