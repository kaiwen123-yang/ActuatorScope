"""First 144 fit parents train the pilot. The following 72 fit parents test the solver.
The early two draws use asymmetric coupling between mechanisms. No fresh WA draw is read."""
from wa_metrics import *
from mx_wapilot import PILOT
from wa_fields import unit
from wa_solver import raw,core
SELECT=slice(144,216)
DEP=SOURCE+("mx_wapilot.py",DIR/"wabase/fit/done.json",DIR/"wapilot/summary/done.json",
     *tuple(DIR/"wapilot"/key(k,PILOT[0])/"done.json"for k in MODES))
def legal(out):
    d=fields("fit",SELECT)
    bank=suite(d,{k:predict(d,load(k,graph="wapilot",seeds=PILOT))for k in MODES})
    opts=[(k,k,24.)for k in bank]+[("nominal","joint",0.),("light","joint",6.),("tight","joint",96.)]
    ans=[];stats=[];bad=0;invariant=[];original=[]
    for i in range(len(d["h"])):
        branch=[]
        for j in (0,1):
            A,c=geometry(d["anchor"][i,j].astype(float))
            z=[]
            for label,k,weight in opts:
                v=b=bank[k][i,j]
                u,info=action(A,c,v,weight,check=True)
                if weight>0.:
                    if info["valid"]:stats.append(info)
                    else:bad+=1
                if label=="joint":
                    same=action(A,c,b[::-1],weight)[0]
                    invariant.append(abs(same-u).max())
                if label=="nominal":
                    q=d["probe"][i,j,0]
                    if u.any():original.append(float(abs(q-unit(u)).max()))
                z.append(unit(u))
            branch.append(z)
        ans.append(branch)
    v=np.array(ans)
    assert np.isfinite(v).all()
    np.savez(out/"prior.npz",**bank)
    np.savez(out/"choices.npz",v=v,labels=[a[0]for a in opts])
    result(dict(solves=len(stats)+bad,valid=len(stats),bad=bad,parent=len(v),invariance=max(invariant),
       original=max(original),common=len(original),**{k:max(float(q[k])for q in stats)for k in
          ("primal","stationarity","tight","complementarity","relative_comp","iterations","norm")}))
def evaluate(out):
    plan=dep("predict");d=fields("fit",SELECT)
    with np.load(verify(DIR/"wabase"/"fit")/"labels.npz")as a:y=a["theta"][SELECT].astype(float)
    with np.load(plan/"prior.npz")as a:
        m={k:score(a[k],y,d["probe"])for k in a.files}
    with np.load(plan/"choices.npz")as a:b={k:directional(a["v"][:,:,i,:],y)for i,k in enumerate(a["labels"])}
    for name,data in (("quality",m),("directions",b)):
        rows,pairs=comparison(data,{"all":np.arange(len(y))})
        export(out/(name+".csv"),rows);export(out/(name+"_pairs.csv"),pairs)
    result(json.loads((plan/"result.json").read_text()))
def plan():
    return {"predict":Task("mx_waoptcheck.py",("predict",),files=DEP),
            "summary":Task("mx_waoptcheck.py",("summary",),("predict",))}
if __name__=="__main__":
    dict(predict=legal,summary=evaluate)[sys.argv[1]](Path(os.environ["MX_OUT"]))
