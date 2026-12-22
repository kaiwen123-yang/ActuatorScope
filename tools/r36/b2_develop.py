"""Development-only 25 plan comparisons under identical controls and per-metric audits."""
from common import *
import b2_plant as b,b2_points as ref,b2_pointscore as ps
from concurrent.futures import ProcessPoolExecutor
import sys

SEEDS=(4101,4102,4103)
MODES=('physical','plain','query','effect','cross','joint','reverse','frozen','gru')
COLUMNS=[0,1,2,3,4,6,7,8,9,5]
RULES={"nomargin":(0.,1.),"mild":(.35,.25),"strict":(1.,.08)}
def act(x,k=0.,risk=1.):
    # Use only forecast increments and conditional risk, never the realized pass mask.
    bound=x[...,ps.BURDEN]+k*x[...,np.array(ps.BURDEN)+12]
    eligible=(bound<=1.e-7).all(-1)&(x[...,24]<=risk+1.e-6)
    check(eligible[...,0].all(),"anchor")
    loss=x[...,0]+k*x[...,12]
    return np.where(eligible,loss,np.inf).argmin(-1)
def refdata(tag):
    with np.load(ps.DIR/f"{tag}.npz") as z:
        check(np.array_equal(z['sig'],[*ref.sig(),sha(Path(ps.__file__))]),"point identity")
        return {k:z[k] for k in z if k!='sig'}
def levels(x,baseline,point):
    # x is seed x parents x measures
    q=x.mean(0);same=q-point
    delta=x-baseline[None]
    inc=delta[:,:,ps.BURDEN].max(2)
    switch=abs(delta[:,:,0])>1e-7
    return dict(mean=q.mean(0)[COLUMNS].tolist(),gain=float(-same[:,0].mean()),
        cost_change=same.mean(0)[COLUMNS].tolist(),any_up=int((inc>1e-10).any(0).sum()),
        risk=float((inc>1e-10).mean()),switch=float(switch.mean()),
        worst5=float(np.sort(q[:,0])[-int(np.ceil(.05*len(q))):].mean()),
        win=int((same[:,0]<-1.e-7).sum()),loss=int((same[:,0]>1.e-7).sum()))
def prices(tag,mode,count):
    rows={}
    for seed in SEEDS:
        src=b.HOME/'passive'/f"{tag}_{seed}_{mode}_{count}.npz"
        with np.load(src) as z:
            for k in ('cleanIS','robustIS','direct','center'):
                if k in z:rows.setdefault(k,[]).append(z[k])
    return {k:np.stack(v,0) for k,v in rows.items()}
def group(args):
    tag,mode,count=args
    x=refdata(tag);truth=x["truth"];base=truth[:,0];gn=x["actual"][:,-1]
    menu=prices(tag,mode,count)
    index=np.arange(len(truth))
    out={}
    for name,q in menu.items():
        for key,(k,risk) in RULES.items():
            if name=="center" and key!="nomargin":continue
            a=act(q,k,risk)
            y=truth[index[None],a]
            out[name+"_"+key]=levels(y,base,gn)
    return mode,out
def main(tag,count,modes):
    verify()
    check(tag in ("dev","pilot","cal"),"development only")
    with ProcessPoolExecutor(5) as pool:table=dict(pool.map(group,[(tag,m,count) for m in modes]))
    x=refdata(tag);v=x["truth"];y=x["actual"][:,-1];n=len(y)
    avail=(v[:,:,ps.BURDEN]<=y[:,None,ps.BURDEN]+1.e-10).all(2)
    best=np.where(avail,v[:,:,0],1.e6).min(1)
    gain=y[:,0]-best
    by={name:dict(n=int(len(gain[i::6])),upper_mean=float(gain[i::6].mean()),
        positive=int((gain[i::6]>1.e-7).sum())) for i,name in enumerate(b.FAMILY)}
    strong={k:levels(x["actual"][:,i][None],v[:,0],y) for i,k in enumerate(ref.NAMES)}
    report("b2_screen_"+tag,summary=table,baseline=strong,rooms=by,decision_cases=n,parents=n//6,
        count=count,columns=[b.FIELDS[c] for c in COLUMNS],source=sha(Path(__file__)))
    for name in table:
        print(name,[(k,round(u["gain"],5),round(u['risk'],4))for k,u in table[name].items()])
if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]),sys.argv[3:] or MODES)
