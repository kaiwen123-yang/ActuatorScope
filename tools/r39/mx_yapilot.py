"""Four input classes, whole-segment versus 50 ms propagation, and paired-causality checks."""
from mx_yaports import *
from mx_flow import digest
from time import perf_counter
CASES=(("fit",54),("dev",1),("dev",2),("dev",3))
def check(k,j):
    r,i,s,prefix,hold,values=prepare(k,j);errors=[];goals=[]
    for arm,cmd,states in zip(keys(i),prefix,hold):
        env=init_world(s,r,arm,2,0)
        try:
            for h,z in enumerate(cmd):env.advance(h,z)
            saved=env.o.state()
            for v in states:
                stream=v[:,43:49]
                tests,_=inject(stream,cmd[-1],s[0]["ref"]["q"],.0003)
                for pos,u in enumerate((stream,tests[0],tests[23],tests[-1])):
                    env.o.restore(saved)
                    original=np.vstack([env.advance(t+25,x)for t,x in enumerate(u)])
                    env.o.restore(saved)
                    bulk=env.o.step(np.repeat(u,50,axis=0),env.c["env"][1250:3200])
                    errors.append(abs(bulk-original).max())
                    if pos==0:goals.append(abs(readings(bulk,s[0]["ref"]["request"][1250:],u)[:,:49]-v).max())
        finally:env.reset_parameters()
    items,t=subject(k,j,True)
    assert max(errors+goals)<1.e-7
    return dict(split=k,j=j,full=max(errors),hold=max(goals),checks=len(errors),index=len(goals),
           causal=t[:,1].max(),measured=int(t[:,3].sum()))
def plan():
    a=[]
    for k,j in CASES:
        a.extend([DIR/"zsdata"/("p"+source(k,j))/"done.json",DIR/"wameasure"/token(k,j,0)/"done.json"])
    return {"check":Task("mx_yapilot.py",files=F+tuple(a))}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    rows=[check(k,j)for k,j in CASES]
    export(out/"checks.csv",rows)
    result(dict(n=len(rows),steps=sum(q["checks"]for q in rows),
                maxgap=max(max(v["full"],v["hold"],v["causal"])for v in rows)))
