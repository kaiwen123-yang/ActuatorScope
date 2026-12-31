"""Post-hoc single case. Uses true simulator responses as an oracle to test control authority only.
Each stage identifies which information it consumed. No label from this graph is used for deployment."""
from mx_wncase import (F,OPTIONS,source,tag,weigh,load_control,sw_sample,play,joint_contact,
                      DIR,verify,dep,result,Task,export,np,json,sys,os,Path)
from zk_io import init_world
from zs_basis import changes,matrix,IDX,EPS
from scipy.optimize import linprog,OptimizeWarning
import warnings
R,I=4280031,44
Q=OPTIONS.index("primary")
E=OPTIONS.index("early_alone")
P=OPTIONS.index("hold")
TARGET=10
CAP=.005
U=matrix()[:,12:]
VIRTUAL=("frozen","fraction","half","free")
S=F+("mx_worecourse.py","zs_basis.py",DIR/"wmtrial"/tag(R,I)/"done.json",
      DIR/"wmtrial"/("x"+tag(R,I))/"done.json",DIR/"wncase/summary/done.json")
def old():
    p=verify(DIR/"wmtrial"/("x"+tag(R,I)))
    return source(R,I),np.load(p/"scored.npz")["y"]
def grid():
    u=changes()
    return np.concatenate((u[:1],u[13:61],u[73:121]))
def episode(h,rep,sub):
    s=sw_sample(R,I);m=load_control(["fuse"]);w=weigh()[h][0]
    return s,m,w
def trace(s,r,den,cmd,expected):
    v=init_world(s,R,I,den,r)
    try:raw=np.vstack([v.advance(j,k)for j,k in enumerate(cmd)])
    finally:v.reset_parameters()
    current=raw[:,28]
    assert abs(np.sqrt(np.mean(current**2))-expected[20])<1.e-10
    return current
def condition(h,r,den,out):
    v,z=old();s,m,w=episode(h,r,den)
    ref=z[h,2*r+(den==4)]
    signals=[];gap=0.;arms=[];sent=None
    for j in (P,E,Q):
        y,cmd=play(s,m,w,R,I,v["u"][h,j],v["z"][h,j],den,r)
        gap=max(gap,float(abs(y-ref[j]).max()))
        a=trace(s,r,den,cmd,y)
        if j==Q:sent=cmd[:30];arms.append(y)
        signals.append(a)
    t=np.stack(signals)
    # Integrate the change of squared electrical effort over successive time intervals.
    x=t*t;cost=[]
    for l,u in ((0,18),(18,25),(25,30),(30,46),(46,64)):
        val=x[:,l*50:u*50].sum(1)/len(x[0])
        cost.append([val[0],val[1]-val[0],val[2]-val[1]])
    assert np.max(abs(np.array(cost)[0][1:]))<1.e-16 and np.max(abs(np.array(cost)[:3,2]))<1.e-16
    closure=float(abs(sum(a+b for _,a,b in cost)-(ref[Q,20]**2-ref[P,20]**2)))
    assert gap<1.e-9 and closure<1.e-10
    for d in grid()[1:]:
        zz=v["z"][h,Q]+d
        assert not zz[:5].any()
        if abs(zz).max()>.005001 or abs(zz+v["u"][h,Q,10:]).max()>.005001:raise ArithmeticError("out of authority")
        y,cmd=play(s,m,w,R,I,v["u"][h,Q],zz,den,r)
        np.testing.assert_array_equal(sent,cmd[:30]);arms.append(y)
    y=np.stack(arms)
    assert y.shape==(97,40)and np.isfinite(y).all()
    np.savez(out/"jets.npz",y=y,power=cost)
    result(dict(history=h,future=r,sub=den,calls=len(arms)-1,checks=3,gap=gap,closure=closure))
def name(h,r,d):return "c"+str(h)+str(r)+str(d)
def conditions():return [(h,r,d)for h in range(3)for r in (0,1)for d in (2,4)]
def lp(G,y,b,u,z,fraction,minimum):
    # The remaining 48-coefficient addition uses only u30 onward. Work in milliradians for conditioning.
    diff=y-b
    assert (diff[:,TARGET]>0.).all()and np.delete(diff,TARGET,1).max()<=1.e-7
    rows=[];rhs=[]
    for j,g in enumerate(G):
        q=np.zeros((30,49));q[:,:48]=.001*g
        capacity=np.full(30,1.e-7)
        capacity[0]=-.000001;capacity[1]=-.01001
        limit=(capacity-diff[j])*fraction
        # Hard comparisons on all other continuous rows. Loss of contact remains an external check.
        limit[TARGET]=-diff[j,TARGET]-(.00005 if minimum else 0.)
        if not minimum:q[TARGET,-1]=-.001
        rows.append(q);rhs.append(limit)
    for sign in (-1.,1.):
        rows.append(np.pad(sign*.001*U,((0,0),(0,1))))
        rhs.append(np.minimum(.00375-sign*z.ravel(),CAP-sign*(z+u[10:]).ravel()))
        if minimum:
            rows.append(np.column_stack((sign*np.eye(48),-np.ones(48))))
            rhs.append(np.zeros(48))
    A=np.vstack(rows);b0=np.concatenate(rhs)
    scale=np.linalg.norm(A,axis=1).clip(min=1.e-6)
    A=A/scale[:,None];b0=b0/scale
    c=np.r_[np.zeros(48),1.]
    limits=[(-3.75,3.75)]*48+([(0.,3.75)]if minimum else [(None,None)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        h=linprog(c,A,b0,bounds=limits,method="highs",
                   options={"threads":1,"primal_feasibility_tolerance":1.e-8,"dual_feasibility_tolerance":1.e-8})
    if h.status==2:return np.zeros_like(z),dict(feasible=0,objective="",error=0.)
    assert h.success,h.message
    gap=max(float((A@h.x-b0).max()),float(abs(h.x[:-1]).max()-3.75),0.)
    assert gap<1.e-6
    step=(.001*U@h.x[:-1]).reshape(39,6)
    assert not step[:5].any()and abs(z+step+u[10:]).max()<.005001
    return step,dict(feasible=1,objective=float(h.fun),error=gap)
def solve(out):
    d,old_y=old();plans=[];rows=[];ledger=[]
    for h in range(3):
        data=[]
        for _,r,b in [c for c in conditions()if c[0]==h]:
            e=np.load(dep(name(h,r,b))/"jets.npz")
            data.append(e["y"][:,IDX])
            for t,q in enumerate(e["power"]):
                ledger.append(dict(history=h,future=r,density=b,start=(0,18,25,30,46)[t],old_A2=q[0],early_A2=q[1],late_A2=q[2]))
        surface=np.stack(data)
        derivative=(surface[:,1:49]-surface[:,49:]).swapaxes(1,2)/(2.*EPS)
        b=old_y[h,:,P][:,IDX]
        z=d["z"][h,Q];u=d["u"][h,Q]
        updates=[];tags=[]
        for k,f in zip(VIRTUAL,(0.,.25,.50,1.)):
            for small in (True,False):
                v,stat=lp(derivative,surface[:,0],b,u,z,f,small)
                rows.append(dict(history=h,allowed=k,target="min_radius_mrad"if small else"min_excess_mA",**stat))
                for a in (.5,1.):
                    tags.append(k+("_limited"if small else"_max")+("_half"if a==.5 else"_full"))
                    updates.append(z+a*v)
        plans.append(updates)
    np.savez(out/"options.npz",z=plans,names=tags)
    export(out/"separation.csv",rows);export(out/"energy.csv",ledger)
    result(dict(history=3,programs=len(rows),feasible=sum(r["feasible"]for r in rows),maxerr=max(r["error"]for r in rows)))
def compare(h,out):
    d,v=old()
    u=d["u"][h,Q];z=np.load(dep("solve")/"options.npz")["z"][h]
    s,m,w=episode(h,0,2);count=0;data=[]
    for r in (0,1):
        for b in (2,4):
            row=[];memo={}
            for x in z:
                k=x.tobytes()
                if k not in memo:
                    y,_=play(s,m,w,R,I,u,x,b,r);memo[k]=y;count+=1
                row.append(memo[k])
            data.append(row)
    np.savez(out/"score.npz",y=data)
    result(dict(history=h,calls=count))
def close(out):
    d,old_y=old();u=np.load(dep("solve")/"options.npz")
    rows=[];v=np.stack([np.load(dep("p"+str(h))/"score.npz")["y"]for h in range(3)])
    b=old_y[:,:,P,None,:]
    dev=v-b;ok=joint_contact(v,b)
    for j,label in enumerate(u["names"]):
        eff=dev[:,:,j,16:]
        rows.append(dict(method=label,cells=12,complete=int(ok["joint"][:,:,j].sum()),large=int((ok["joint"][:,:,j]&(-dev[:,:,j,1]>.01)).sum()),
             task=int(ok["task"][:,:,j].sum()),over5=int(ok["over5"][:,:,j].sum()),fifth_up=int((eff[:,:,4]>1.e-7).sum()),
             other=int((np.delete(eff,4,2)>1.e-7).sum()),mean_mA=1000.*eff[:,:,4].mean(),
             worst_mA=1000.*eff[:,:,4].max(),slide_min=-dev[:,:,j,1].max(),
             shift_mrad=1000.*abs(u["z"][:,j]-d["z"][:,Q]).max()))
    export(out/"trials.csv",rows)
    parts=[json.loads((dep(name(*c))/"result.json").read_text())for c in conditions()]
    result(dict(root=R,parent=I,oracle=True,programs=len(rows),calls=sum(v["calls"]for v in parts)+
        sum(json.loads((dep("p"+str(h))/"result.json").read_text())["calls"]for h in range(3)),
        replay=sum(v["checks"]for v in parts),maxgap=max(v["gap"]for v in parts),closure=max(v["closure"]for v in parts)))
def plan():
    q={name(*c):Task("mx_worecourse.py",("condition",*c),files=S)for c in conditions()}
    q["solve"]=Task("mx_worecourse.py",("solve",),tuple(q))
    for h in range(3):q["p"+str(h)]=Task("mx_worecourse.py",("compare",h),("solve",))
    q["summary"]=Task("mx_worecourse.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);mode=sys.argv[1]
    if mode=="condition":condition(*map(int,sys.argv[2:]),out)
    elif mode=="solve":solve(out)
    elif mode=="compare":compare(int(sys.argv[2]),out)
    else:close(out)
