"""Extra tangent constraints on each stop and on effort before and after the late command."""
from tw_kernel import geometry,np,bound
from tn_solver import constraints,step,optimize
from tt_repair import init,estimate,prior,front
from tq_control import passage,material,context,later,recovery,RADIUS,START,RULES,plant,pack
import time

VERSIONS=("plain","stops","effort","both")
NAMES=("hold",*(r+"_"+m for r in RULES for m in VERSIONS))
def expand(view,radius,robust=False,mode="plain"):
    A,b,c,H=constraints(view,radius,robust)
    extra=[];weight=[]
    if mode in ("stops","both"):
        # Close to the peak, protect a larger fraction of the available directional margin.
        D=view["angles"];length=np.linalg.norm(D,axis=1)
        use=length>.1
        margin=.075+.24*np.exp(-np.maximum(view["delta"],0.)/1.25)
        extra.append(D[use]/length[use,None]);weight.append(margin[use])
    if mode in ("effort","both"):
        # The most frequent loads on the prior development stream. Keep the full all-joint requirements.
        idx=np.array([2,4,8,10])
        D=view["parts"][:,idx].reshape(-1,48)
        length=np.linalg.norm(D,axis=1);use=length>1.e-6
        extra.append(D[use]/length[use,None]);weight.append(np.full(int(use.sum()),.22))
    if extra:
        hk=np.concatenate(weight)
        A=np.vstack([A,*extra]);b=np.r_[b,np.zeros(len(hk))];c=np.r_[c,hk]
    return A,b,c,H
def law(mode):
    assert mode in VERSIONS
    return lambda *args:expand(*args,mode=mode)
def first(d,co,worlds,mode):
    op=bound(optimize,step=bound(step,constraints=law(mode)))
    return op(d,co,worlds)
def second(d,base,co,worlds,mode):
    items=[w["par"]for w in worlds]
    table={id(w["par"]):w for w in worlds}
    op=bound(recovery,geometry=lambda obj,p,*_:table[id(p)],constraints=law(mode))
    return op(d,base,co,items)
def prepare(d,co,bank,start):
    return [geometry(d,p,co,start)for p,_ in bank]
def choices(r,i,h,rep,den,nets,group="dev",rules=RULES):
    tr,profile,gain=material(r,i,"brake",h,group)
    d,co=context(r,i,h,den,rep=rep,case=group)
    plans=[np.zeros_like(d.cmd)];cert=[];seconds=[];observed=[];gaps=[];leaders=[]
    for rule in rules:
        t0=time.perf_counter()
        old=estimate(d,co,prior(d,nets,rule))
        worlds=prepare(d,co,old,24)
        common=time.perf_counter()-t0
        gaps.extend(w["gap"] for w in worlds)
        for m in VERSIONS:
            t=time.perf_counter()
            a,proof=first(d,co,worlds,m)
            duration=common+time.perf_counter()-t
            current=passage(tr,profile,gain,r,i,den,rep,d.cmd+a)
            u=later(d,current,a)
            t=time.perf_counter()
            new=estimate(u,co,prior(u,nets,rule),old)
            vs=prepare(u,co,new,START)
            b,checked=second(front(d,a),d.cmd,co,vs,m)
            spent=time.perf_counter()-t
            gaps.extend(w["gap"]for w in vs)
            assert not a[:24].any()and not b[:START].any()
            seconds.append([duration,spent]);cert.append([proof,checked]);plans.append(a+b)
            leaders.append(a);observed.append(current["obs"])
    z=np.stack(plans)
    assert abs(z).max()<RADIUS+1.e-9 and abs(np.diff(z+d.cmd,axis=1)).max()<.02500001
    assert abs(z+d.cmd-d.q).max()<.12000001
    return dict(delta=z,cmd=d.cmd,prefix=d.obs,feedback=np.stack(observed),proof=np.stack(cert),wall=np.stack(seconds),
               gap=np.asarray(max(gaps)),leader=np.stack(leaders))
def regression():
    import mx_tqplan
    from mx_flow import DIR,verify
    from mx_tnplan import tag
    from tt_repair import NAMES as C
    nets=init()
    for r,i,j in ((4900031,0,0),(4900032,1,3)):
        v=choices(r,i,*mx_tqplan.SPEC[j],nets)
        with np.load(verify(DIR/"ttplan"/tag(r,i))/"update.npz")as f:
            a=f["delta"][j,2::3]
        delta=v["delta"][1::4]
        assert abs(delta-a).max()<1.e-10
        print(r,i,'old',abs(delta-a).max(),'peak',abs(v["delta"]).max(),'fit',v["gap"])
        print("times",(v["wall"]*1.e3).round().T)
        print("scale",v["proof"][:,:,2].T)
