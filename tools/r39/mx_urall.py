"""Privileged ceiling of the generated action set. Replay the unexecuted candidates; never change a registered decision."""
from mx_ueexec import *
from mx_ueplan import LABELS
from ub_roll import record,observer,act
from ue_budget import candidates2
from mx_vbfit import models
from vb_signal import sense
from dx_contactctl import joint_contact,evaluate_contact
from qx_stats import export
def cases(r,i,views=3):
    k=tag(r,i)
    with np.load(verify(DIR/"ueplan"/k)/"plan.npz")as f:p=dict(f)
    with np.load(verify(DIR/"ueexec"/k)/"real.npz")as f:existing=f["y"]
    m=load_control(["fuse"]);weights=weigh();net=models("paired");s=sw_sample(r,i);gap=0.;roles=[];cells=[];selected=[];out=[]
    for t in range(views*4):
        h=t//4;w=weights[h][0];rep=t%4//2;den=(2,4)[t%2]
        env=init_world(s,r,i,den,rep);prefix=[];x=[];pack=[]
        try:
            a=controller(s,m,w,geometry=False);wire=p["wire"][t]
            for j,u in enumerate(wire):
                y=env.sensed(j);pack.append(y.copy())
                if not j:a.start_step(y,s[0]["d"]["m0"],s[3])
                a.ctrl.pi.committed=u.copy();a.step(j,y);x.append(sense(a,j,y,u));prefix.append(env.advance(j,u))
            old=p["moves"][t,0];W,past,mu=record(a,x,net,old)
            ledger={l:p[l][t]for l in ("used","free","past","natural")}
            menu,stats=candidates2(a.geom,W,past,old,ledger,p["old"][t])
            assert len(menu)==int(p["count"][t]) and np.array_equal(stats,p["stats"][t])
            Z=np.stack([v[1]for v in menu])
            distance=abs(p["moves"][t,:,None]-Z[None]).max((2,3))
            idx=distance.argmin(1)
            gap=max(gap,float(distance.min(1).max()))
            assert np.array_equal(np.array([LABELS.index(menu[v][0])for v in idx]),p["role"][t])
            st=env.o.state();primary=existing[t,len(REF):]
            for j,(role,z,reason) in enumerate(menu):
                reuse=np.where(idx==j)[0]
                if len(reuse)and j!=0:
                    score=primary[reuse[0]]
                else:
                    env.o.restore(st);agent=observer(s,m,w,pack,wire)
                    u,v=act(agent,z,lambda l:env.sensed(l+33),lambda l,c:env.advance(l+33,c))
                    assert np.array_equal(z[:5],old[:5])
                    # Signal-specific diagnostic columns are not used for any comparison.
                    score=evaluate_contact(a.ref,(np.vstack((*prefix,v)),np.zeros(64),np.zeros(64),np.zeros(64),np.vstack((wire,u))))
                if j==0:
                    use=np.r_[0:7,16:40]
                    gap=max(gap,float(abs(score[use]-primary[0,use]).max()))
                out.append(score[np.r_[0:7,16:40]]);roles.append(LABELS.index(role));cells.append(t);selected.append(int(bool(len(reuse))))
        finally:env.reset_parameters()
    plant.robot.cache_clear();assert gap<1.e-9
    return dict(y=np.array(out),role=np.array(roles),cell=np.array(cells),chosen=np.array(selected)),dict(n=len(out),calls=len(out)-sum(selected),checks=views*4,gap=gap)
M=("force","task","task_rms","task_peaks","complete","large","dual","omit_J1","omit_J6","omit_J16")
def measures(y,b,old):
    e=y-b;force=(e[:,:2].max(1)<-1.e-7);task=force&(e[:,2:7].max(1)<=1.e-7)
    m=e[:,7:];full=task&(m.max(1)<=1.e-7)
    def omit(which):return task&(np.delete(m,[k for j in which for k in range(j,24,6)],1).max(1)<=1.e-7)
    return np.column_stack((force,task,task&(m[:,:12].max(1)<=1.e-7),task&(m[:,12:].max(1)<=1.e-7),full,
           full&(e[:,1]<-.01),full&((y[:,7:]-old[:,7:]).max(1)<=1.e-7),omit([0]),omit([5]),omit([0,5])))
def grade(out):
    results=[];raw=[];counts=[];calls=0;total=0;gap=0.;breaks=[]
    for r,i in POP:
        p=dep(tag(r,i));meta=json.loads((p/"result.json").read_text());calls+=meta["calls"];total+=meta["n"];gap=max(gap,meta["gap"])
        with np.load(p/"all.npz")as f:x=dict(f)
        with np.load(verify(DIR/"ueexec"/tag(r,i))/"real.npz")as f:
            y=np.take(f["y"],np.r_[0:7,16:40],axis=2)
            hist=(f["earlier"]>f["y"][:,0,28:]+1.e-7).any(1);breaks.append(hist)
        b=y[:,0];a=y[:,len(REF):];t=x["cell"];z=measures(x["y"],b[t],a[t,0])
        L=len(NAMES);full=measures(a.reshape(-1,31),np.repeat(b,L,0),np.repeat(a[:,0],L,0)).reshape(12,L,-1)
        fixed=full.all(0).any(0);switched=full.any(1)
        best=np.stack([z[t==k].any(0)for k in range(12)])
        shared=np.stack([z[(t==k)&(x["chosen"]>0)].any(0)for k in range(12)])
        assert np.array_equal(shared,switched)and np.all(fixed<=switched.all(0))and np.all(switched<=best)
        assert not (best[:,M.index("complete")]&hist).any()
        raw.append(np.stack((fixed,switched.all(0),best.all(0),switched.sum(0),best.sum(0))))
        for j,label in enumerate(LABELS):
            ix=x["role"]==j
            counts.append(dict(root=r,parent=i,role=label,n=int(ix.sum()),passed=int(z[ix,M.index("complete")].sum()),
                unchosen=int((ix&(x["chosen"]==0)).sum()),successful_unchosen=int((ix&z[:,M.index("complete")]&(x["chosen"]==0)).sum())))
    v=np.stack(raw);rows=[];idx=np.array(POP)[:,1]
    for g,I in (("all",idx>=0),("play",idx%4==2),("reversal",idx%4==3)):
        for j,k in enumerate(M):
            b=v[I,:,j].sum(0)
            rows.append(dict(group=g,quantity=k,n=int(I.sum()),fixed=b[0],switch=b[1],any=b[2],ten_cells=b[3],all_cells=b[4]))
    export(out/"ceiling.csv",rows);export(out/"origin.csv",counts)
    result(dict(systems=len(POP),total=total,additional=calls,checks=len(POP)*12,gap=gap,irreversible=int(np.sum(breaks))))
def plan():
    f=EF+("mx_urall.py","mx_ubbranch.py","ub_roll.py","dx_contactctl.py",TOP/"experiments/r39/ur_all.md",DIR/"ueexec/summary/done.json")
    q={tag(r,i):Task("mx_urall.py",(r,i),files=f+(asset("ueexec",r,i),asset("ueplan",r,i)))for r,i in POP}
    q["summary"]=Task("mx_urall.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:]);x,c=cases(r,i);np.savez(out/"all.npz",**x);result(c)
