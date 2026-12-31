"""Inject the actual finite movements chosen by the optimistic local programs. Strictly a privileged diagnostic."""
from mx_yxauthority import *
from mx_yaports import prepare,keys,init_world,readings,cost,plant,token,source
from mx_ybfit import arrays
from mx_core import clip_command
MODES=("estimated","predicted","measured03","measured30")
POLICY=("opt","margin")
RATIOS=(1.,.65,.36,.15)
def act(A,b):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options detected.*")
        a=linprog(np.r_[np.zeros(48),-1.],A_ub=A,b_ub=b,bounds=(None,None),method="highs",
                options=dict(threads=1,primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
    if not a.success:raise ArithmeticError(a.message)
    return a.x
def pair(G):
    _,_,A,c=scope(G,3);x=act(A,c);t=x[-1]
    R=G.reshape(-1,48)
    size=np.linalg.norm(R,axis=1);grad=R[size>1.e-9]/size[size>1.e-9,None]
    threshold=min(.90*t,max(.45*t,10.5))
    if t<1.e-6:z=np.zeros(49)
    else:
        new=np.column_stack((grad,np.ones(len(grad))))
        panel=np.pad(np.vstack((T,-T,1000.*SCALE*G[:,1])),((0,0),(0,1)))
        rhs=np.r_[np.ones(2*len(T)),np.repeat(-threshold,len(G)),np.zeros(len(new))]
        z=act(np.vstack((panel,new)),rhs)
    if z[-1]<=0.:z*=0.
    v=np.stack((x[:48],z[:48]))*SCALE
    assert abs(v@T.T).max()<=SCALE+1.e-8
    return v,t,threshold
def response(env,state,u,target,cmd,origin,early):
    wire=[];prev=cmd[-1];hit=0
    for a in u:
        v,c=clip_command(a,prev,origin);hit+=int(c);wire.append(v);prev=v
    wire=np.stack(wire)
    env.o.restore(state);p=env.o.step(np.repeat(wire,50,axis=0),env.c["env"][1250:3200])
    y=readings(p,target[1250:],wire)
    q=cost(y,early,p[1650:,50].max())
    return np.r_[q,np.mean(p[:1050,50]<.1)],hit
def run(k,i):
    r,j,s,cmd,hold,values=prepare(k,i)
    with np.load(verify(DIR/"yaports"/key(k,i//4*4))/"response.npz")as d:observed=d["G"][i%4]
    with np.load(verify(DIR/"yadirect"/key(k,i//12*12))/"observed.npz")as d:estimated=d["gradients"][i%12]
    with np.load(verify(DIR/"ybpredict/joint")/(k+".npz"))as d:pred=d["G"][i,...,:48].astype(float)
    actions=[];bounds=[];expected=[];active=[];alltruth=[];hits=[];maxgap=0.
    for h,arm in enumerate(keys(j)):
        cases=(estimated[h],pred[h,None],observed[h,:,0],observed[h,:,1])
        plans=[];limits=[];prediction=[]
        for G in cases:
            a,t,y=pair(G);plans.append(a)
            limits.append([t,y]);prediction.append((a@G.swapaxes(-1,-2)).max(0))
        a=np.stack(plans)[:,:,None,:]*np.array(RATIOS)[None,None,:,None]
        moves=(a@T.T).reshape(-1,39,6)
        assert not moves[:,:5].any()and abs(moves).max()<=.00080001
        env=init_world(s,r,arm,2,0);target=s[0]["ref"]["request"]
        res=[];cap=[]
        try:
            v=np.vstack([env.advance(idx,c)for idx,c in enumerate(cmd[h])])
            early=readings(v,target[:1250],cmd[h]);state=env.o.state()
            for z,b in enumerate(hold[h]):
                u=b[:,43:49]
                base,_=response(env,state,u,target,cmd[h],s[0]["ref"]["q"],early)
                maxgap=max(maxgap,float(abs(base[:30]-values[h,z]).max()))
                vals=[];clipped=[]
                for q in moves:
                    y,c= response(env,state,u+q,target,cmd[h],s[0]["ref"]["q"],early)
                    vals.append(y-base);clipped.append(c)
                res.append(np.array(vals).reshape(4,2,4,31));cap.append(np.array(clipped).reshape(4,2,4))
        finally:env.reset_parameters()
        truth=np.stack(res);alltruth.append(truth);hits.append(np.stack(cap))
        actions.append(a);bounds.append(np.stack(limits));expected.append(np.stack(prediction))
    plant.robot.cache_clear();assert maxgap<1.e-7
    return dict(delta=np.stack(alltruth),clips=np.stack(hits),prediction=np.stack(expected),bounds=np.stack(bounds),alpha=np.stack(actions)),maxgap
def plan():
    f=SOURCE+("mx_yyfinite.py","mx_yxauthority.py","mx_ybfit.py",TOP/"experiments/r39/yy_finite.md",
       DIR/"yxauthority/summary/done.json",DIR/"ybpredict/joint/done.json")
    q={}
    for j in range(0,96,12):
        extra=(DIR/"yadirect"/key("dev",j)/"done.json",)
        extra+=tuple(DIR/"yaports"/key("dev",i)/"done.json"for i in range(j,j+12,4))
        extra+=tuple(DIR/"wameasure"/token("dev",i,0)/"done.json"for i in range(j,j+12))
        extra+=tuple(DIR/"zsdata"/("p"+source("dev",i))/"done.json"for i in range(j,j+12,2))
        q["d"+str(j)]=Task("mx_yyfinite.py",(j,),files=f+extra)
    q["summary"]=Task("mx_yyfinite.py",("summary",),tuple(q));return q
def aggregate(out):
    hist=[];checks=[]
    for j in range(0,96,12):
        p=dep("d"+str(j));hist.append(dict(np.load(p/"actions.npz")));checks.append(json.loads((p/"result.json").read_text()))
    x={k:np.concatenate([v[k]for v in hist])for k in hist[0]}
    d=x["delta"]
    assert d.shape==(96,2,2,4,2,4,31) and np.isfinite(d).all()
    rows=[]
    for p,k in enumerate(MODES):
        top=x["bounds"][:,:,p,0].min(1)
        for j,m in enumerate(POLICY):
            for h,f in enumerate(RATIOS):
                delta=d[:,:,:,p,j,h]
                z=delta.max((1,2))
                q=x["prediction"][:,:,p,j].max(1)*f
                movement=abs(x["alpha"][:,:,p,j,h]@T.T).max(-1)
                for group,I in (("all",np.arange(96)),("novel",np.flatnonzero(np.arange(96)%4>=2)),("known",np.flatnonzero(np.arange(96)%4<2))):
                    a=z[I]
                    force=(a[:,:2].max(1)< -1.e-7)
                    task=force&(a[:,2:6].max(1)<=1.e-7)&(a[:,30]<=1.e-7)
                    rms=(a[:,6:18].max(1)<=1.e-7);peak=(a[:,18:30].max(1)<=1.e-7)
                    full=task&rms&peak
                    rows.append(dict(group=group,source=k,method=m,factor=f,n=len(I),
                        active=int((movement[I]>1.e-10).all(1).sum()),bound=int((top[I]>10.00005).sum()),
                        predicted=int((q[I,1]<-.01).sum()),slide=int((a[:,1]<-.01).sum()),
                        force=int(force.sum()),task=int(task.sum()),task_rms=int((task&rms).sum()),
                        task_peak=int((task&peak).sum()),complete=int(full.sum()),large=int((full&(a[:,1]<-.01)).sum()),
                        affected=int((x["clips"][I,:,:,p,j,h]>0).any((1,2)).sum()),planned_mN=float(-q[I,1].mean()*1000.),
                        actual_mN=float(-a[:,1].mean()*1000.),mean_mN=float(-delta[I,...,1].mean()*1000.)))
    export(out/"effects.csv",rows)
    result(dict(n=len(d),methods=len(rows)//3,logical=int(np.prod(d.shape[:-1])),baselines=4*len(d),gap=max(a["gap"]for a in checks)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":aggregate(out)
    else:
        j=int(sys.argv[1]);a,b=zip(*(run("dev",i)for i in range(j,j+12)))
        np.savez(out/"actions.npz",**{k:np.stack([z[k]for z in a])for k in a[0]})
        result(dict(first=j,n=12,gap=max(b)))
