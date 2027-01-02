"""Online and counterfactual input audits for the scalar stiffness and separated load observers."""
from mx_tzfit import KINDS,SEEDS,SRC,models,DIR,TOP,Task,verify,dep,result,export,key,Path,np,json,sys,os,torch,seed
from mx_trgrade import read
from mx_tulabel import population
from tz_pad import stiffness
from mx_trfit import model as trmodel,model_paths,inputs
from tl_plant import material,plant
from tc_score import paired
from mx_yadirect import bound
from tx_feedback import rollout as old,setup as original_setup,config as default_config
from mx_tasks import ramp
from tm_program import masks
NAMES=("hold","observed","kinematic","direct","coupled",*("original_"+k for k in KINDS),*("mixed_"+k for k in KINDS))
TESTS=(("mixed_physical","original_physical"),("mixed_physical","mixed_coupled"),
       ("mixed_physical","mixed_direct"),("mixed_physical","hold"),("mixed_physical","mixed_learned"),
       ("mixed_physical","mixed_hard"),("mixed_physical","mixed_uncross"),("mixed_physical","mixed_static"),
       ("mixed_physical","kinematic"),("mixed_physical","coupled"),("mixed_direct","original_direct"),
       ("mixed_coupled","original_coupled"),("observed","hold"))
FILES=SRC+("mx_tzmix.py","mx_tzcheck.py","mx_tzdrive.py","mx_txdrive.py","tx_feedback.py","mx_trgrade.py",
     "tm_program.py","tc_score.py","mx_tulabel.py","mx_toshift.py",TOP/"experiments/r39/tz_eval.md",
     DIR/"txdrive/summary/done.json",*(DIR/f/"summary/done.json"for f in ("tzfit","tzmix")),
     *(DIR/f/key(k,s)/"done.json"for f in ("tzfit","tzmix")for k in KINDS for s in SEEDS),
     *(p/"done.json"for k in ("direct","coupled")for p in model_paths(k)))
class Classical:
    def __call__(self,x,p,g,role,cache=None):
        d=-x[...,82]*1000.
        v=(g[...,60:66]*p[...,:6]).sum(-1)
        # Only measured currents, finite differences and the calibrated arm geometry.
        f=p[...,15]
        active=(d>.15)&(f>0.)&(x[...,4]<11.5/76.)
        m=torch.stack((active*d*d,active*d*(f+5.*v)),-1).cumsum(1)
        if cache is not None:m=m+cache
        K=((.20*.895+m[...,1])/(.20+m[...,0])).clamp(.45,1.40)
        force=(d>0.)*torch.relu(K*d-5.*v)
        y=torch.cat((p[...,:15],force[...,None],x[...,56:62]),-1)
        return y,None,m[:,-1:],None,K,K,K*0.
def bundle(name,dev="cpu"):
    if name in ("hold","observed"):return None
    if name=="kinematic":return [Classical()]
    if name in ("direct","coupled"):return trmodel(name,dev)
    group,k=name.split("_")
    return models(k,group=="mixed",dev)
@torch.no_grad()
def common(name,dev="cuda",s="dev",limit=None):
    nets=bundle(name,dev)
    x,p,g,y,_=read(s,2,limit);n=len(y)//8;pop=population(s)[:n]
    true=np.array([stiffness(r,i)for r,i in pop])*.001
    for v in (0,n-1):
        tr,_,_=material(*pop[v],"pad",0,s)
        assert abs(true[v]-.001*tr.e[0,3])<1.e-9
    plant.robot.cache_clear()
    def forward(x,p,g):
        role=torch.full((len(x),),2,dtype=torch.long,device=dev)
        a=[m(x,p,g,role)for m in nets]
        z=torch.stack([q[0]for q in a]).mean(0)
        K=torch.stack([q[4] for q in a]).mean(0) if name not in ("direct","coupled")else z[...,15]*0.
        return torch.cat((z,K[...,None]),-1)
    rows=[];gap=0.
    for l in range(0,len(x),192):
        a,b,c=[v[l:l+192].to(dev)for v in (x,p,g)]
        z=forward(a,b,c)
        if not l:
            a=a.clone();b=b.clone();c=c.clone()
            a[:,8:,32:44]+=1.;a[:,9:]=0.;b[:,9:]=0.;c[:,9:]=0.
            gap=float(abs(forward(a,b,c)[:,:9]-z[:,:9]).max())
            assert gap<1.e-6
        rows.append(z.cpu().numpy())
    out=np.concatenate(rows).reshape(n,2,2,2,76,23)
    err=out[...,:22]-y.numpy().reshape(n,2,2,2,76,22)
    def mae(a):return abs(a.reshape(n,2,-1)).mean(-1,dtype=np.float64)
    K=out[...,-1];k=K-true[:,None,None,None,None]
    dist=dict(force_N=mae(err[...,15]),net_N=mae(err[...,14]),load_N=mae(err[...,15]-err[...,14]),
          window_N=mae(err[...,48:,15]),shaft_mNm=mae(err[...,6:12])*1000.,speed_mrad=mae(err[...,:6])*1000.,
          stiffness_11=mae(k[...,11])*1000.,stiffness_32=mae(k[...,32])*1000.,stiffness_71=mae(k[...,71])*1000.)
    return dist,gap
def plan():
    f=FILES+inputs("dev")+inputs("cal")
    q={s+k:Task("mx_tzcheck.py",(s,k),files=f,gpu=3800)for s in ("cal","dev")for k in NAMES[2:]}
    q["summary"]=Task("mx_tzcheck.py",("summary",),tuple(q));return q
def report(out):
    from mx_tlgrade import ci
    rows=[];tests=[];gap=0.
    for s in ("cal","dev"):
        data={}
        for k in NAMES[2:]:
            f=dep(s+k)
            with np.load(f/"errors.npz")as g:data[k]=dict(g)
            gap=max(gap,json.loads((f/"result.json").read_text())["causal"])
            for j,w in enumerate(("original","shift")):
                fields={q:(v[:,j].mean()if not(q.startswith("stiffness")and k in ("direct","coupled"))else "")for q,v in data[k].items()}
                rows.append(dict(split=s,setting=w,method=k,n=len(data[k]["force_N"]),**fields))
        if s!="dev":continue
        for j,w in enumerate(("original","shift")):
            for k0,k1 in TESTS:
                if k0 not in data or k1 not in data:continue
                cols=[q for q in data[k1]if not q.startswith("stiffness") or k1 not in ("direct","coupled")]
                d=np.stack([data[k1][k][:,j]-data[k0][k][:,j]for k in cols],1)
                a,b=ci(d,93181)
                for l,k in enumerate(cols):
                    tests.append(dict(setting=w,left=k0,right=k1,metric=k,improved=int((d[:,l]>0.).sum()),delta=d[:,l].mean(),lo=a[l],hi=b[l]))
    export(out/"scores.csv",rows);export(out/"pairs.csv",tests);result(dict(n=len(rows),causal=gap))
if __name__=="__main__":
    seed(94121);out=Path(os.environ["MX_OUT"]);s=sys.argv[1]
    if s=="summary":report(out)
    else:
        d,g=common(sys.argv[2],"cuda",s)
        assert all(np.isfinite(x).all()for x in d.values())
        np.savez(out/"errors.npz",**d);result(dict(causal=g))
