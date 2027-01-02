"""Completely re-execute finite nonlinear motions after blind identification and trajectory signing."""
from tn_kin import (prefix,prepare,identify,initial,estimator,material,controls,simulate,forecast_native,
                    schedule_open,system,plant,NOISE,np,law,task_axis,step_command,noise,ZERO)
from tn_solver import geometry,optimize
from tm_program import score,masks,PREP
from tl_plant import play
from mx_tlfit import model,seed
from dx_rate import model_vector
METHODS=("hold","nominal","classic","classic_pair","neural_init","neural","direct","mixed","cautious","short")
def init():
    seed(87241)
    return {k:model(k)for k in ("coupled","direct")}
def context(r,i,h,sub,dose=0.,case="dev",cut=18,rep=0):
    tr,program,kp=material(r,i,"brake",h,case)
    d=prefix(tr,program,kp,r,i,dose,sub,cut,rep)
    return d,prepare(d.q,d.ref,knots=4)
def collect(d,co,nets,loops=4):
    # The display IDs classic/neural/direct describe the packet estimator. The same planner follows.
    priors={k:estimator(d,b)for k,b in nets.items()}
    c=priors["coupled"];direct=priors["direct"]
    nom=initial(d);nom[0]=np.clip(nom[0],-1.50,1.50)
    entries={}
    entries["nominal"]=model_vector(d.geo,nom,0,False)
    diag=[];costs=[]
    for k,mode,z,w in (("classic",2,None,0.),("smooth",0,None,0.),("neural_init",2,c,0.),
                       ("neural",2,c,.38),("direct",2,direct,.38)):
        p,x=identify(d,co,mode,z,loops,w)
        entries[k]=p
        costs.append([x["start"],x["score"],x["steps"]])
    return entries,np.asarray(costs),np.stack([np.r_[y[-1,0:16],p]for y,p in [c,direct]])
def solve(d,co,nets,start=24,loops=4):
    bank,info,state=collect(d,co,nets,loops)
    blocks={k:geometry(d,v,co,start) for k,v in bank.items()}
    cmds={"hold":np.zeros_like(d.cmd)};proof=[np.zeros(7)]
    for name in METHODS[1:]:
        views={"classic_pair":("classic","smooth"),"mixed":("classic","neural"),
               "cautious":("classic","neural","smooth"),"short":("classic","neural")}.get(name,(name,))
        radius=.00048 if name=="short"else .00150
        u,m=optimize(d,co,[blocks[k]for k in views],radius)
        cmds[name]=u;proof.append(m)
    u=np.stack([cmds[k]for k in METHODS])
    assert np.isfinite(u).all()and not u[:,:start].any()
    assert np.max(abs(u+d.cmd-d.q))<=.12000001 and np.max(abs(np.diff(u+d.cmd,axis=1)))<=.02500001
    return dict(cmd=d.cmd,delta=u,proof=np.stack(proof),fit=info,estimate=state,
                fitted=np.stack(list(bank.values())),prefix=d.obs)
def replay(r,i,h,sub,p,dose=0.,case="dev",rep=0,assert_closed=True):
    tr,program,kp=material(r,i,"brake",h,case)
    z=system(tr,program,r,i,sub)
    u=p["cmd"];delta=p["delta"];eta=noise(r,i,48,rep,after=15)
    assert delta.shape[1:]==(48,6)
    if assert_closed:
        data,v,cl=play(tr,program,kp,r,i,dose,sub,rep,raw=True)
        # tl_plant.play normally changes noise after 25 when rep is nonzero.
        # The baseline has not read observations into the command after 500 ms.
        np.testing.assert_array_equal(data["cmd"][:48],u)
        reference=score(tr,v,cl)
    cache={};rows=[];g=0.
    for change in delta:
        y=change.tobytes()
        if y not in cache:
            z=system(tr,program,r,i,sub);initial=z.args[0][30:36].copy()
            seq=u+change
            assert abs(np.diff(seq,axis=0)).max()<.02500001 and abs(seq-tr.q0).max()<.12000001
            # Integrate the two constant-gain stages. Keep all physical samples including the initial hold.
            starts=z.step(np.repeat(seq[:2],50,0),tr.e[:100])
            z.args[0][30:36]=initial*kp
            end=z.step(np.repeat(seq[2:],50,0),tr.e[100:])
            v=np.vstack([starts,end]);n=len(p["prefix"])
            a=v[:n*50:50,np.r_[12:18,24:30]]+eta[:n]
            g=max(g,float(abs(a-p["prefix"]).max()))
            cost=score(tr,v,np.zeros(len(u)))[:-1]
            cache[y]=cost
        rows.append(cache[y])
    assert g<1.e-12,g
    a=np.stack(rows)
    if assert_closed:np.testing.assert_allclose(a[0],reference[:-1],atol=1.e-10,rtol=0.)
    return a,len(cache),g
def pilot(r=4860011,index=0,case="fit"):
    import time
    nets=init()
    for h in (0,1):
        t=time.monotonic()
        d,co=context(r,index,h,2,case=case);s=solve(d,co,nets)
        a,n,g=replay(r,index,h,2,s,case=case)
        m=masks(a,a[:1]);delta=a-a[:1]
        print(index,h,round(time.monotonic()-t,3),"calls",n,"gap",g)
        print([(k,round(x,3),round(y,4),int(task),int(ok))for k,x,y,task,ok in
               zip(METHODS,1.e3*s["proof"][:,-1],-delta[:,1],m["task"],m["full"])])
    plant.robot.cache_clear()
