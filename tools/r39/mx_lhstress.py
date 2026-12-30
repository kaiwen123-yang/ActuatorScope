"""Post-selection falsification only. Never mix successful parents with a complete cohort.
Freeze each previously selected intervention and replay sixteen new hidden sensor-noise streams.
"""
from mx_lhconfirm import *
from mx_lhgrid import GRID_NAMES,POLICIES
from mx_flow import verify_graph
SEQ=tuple(range(2,18))
def witnesses():
    out=[]
    for root in (*ROOTS,C_ROOT):
        for i in range(L):
            if root==C_ROOT:
                p=verify(DIR/"lhgrid"/f"t{i}")
                y=np.load(p/"actual.npz")["y"];names=POLICIES
                eligible=("margin","smooth","robust")
            else:
                p=verify(DIR/"lhconfirm"/identity("t",root,i))
                y=np.load(p/"eval.npz")["y"];names=RANKS;eligible=("smooth","wide","free","robust")
            for name in eligible:
                ok=joint_contact(y[...,names.index(name),:40],y[...,0,:40])["joint"]
                if ok.all():out.append((root,i,name))
    return out
def source(root,i):
    if root==C_ROOT:return DIR/"lhgrid"/f"d{i}"
    return DIR/"lhconfirm"/identity("d",root,i)
def repeat(root,i,name,out):
    s=sw_sample(root,i);w=weigh();m=load_control(["fuse"])
    path=verify(source(root,i))
    a=dict(np.load(path/("legal.npz"if root==C_ROOT else"plans.npz")))
    runs=0;records=[]
    for j,weights in enumerate(w):
        if root==C_ROOT:idx=int(a["picks"][j,0])if name=="robust"else GRID_NAMES.index(name)
        else:idx=int(a["picks"][j,-1])if name=="robust"else FROZEN.index(name)
        v=a["moves"][j,idx]
        assert np.max(abs(v))>1.e-10
        trials=[]
        for r in SEQ:
            for sub in (2,4):
                b=episode(s,m,weights[0],root,i,r,sub)
                z=episode(s,m,weights[0],root,i,r,sub,forced=v)
                np.testing.assert_array_equal(b["cmd"][:25],z["cmd"][:25])
                np.testing.assert_array_equal(b["proof"],z["proof"])
                if sub==2:np.testing.assert_array_equal(b["cmd"][:25],a["cmd"][j])
                trials.append(np.stack((b["y"],z["y"])))
                runs+=2
        records.append(np.stack(trials).reshape(len(SEQ),2,2,41))
    save(out/"noise.npz",scores=np.stack(records))
    result(dict(root=root,parent=i,method=name,runs=runs))
def close_stress(out):
    rows=[];weights=[];calls=0
    for j,(root,i,name)in enumerate(witnesses()):
        p=dep("case"+str(j));meta=json.loads((p/"result.json").read_text())
        assert (root,i,name)==(meta["root"],meta["parent"],meta["method"])
        calls+=meta["runs"]
        z=np.load(p/"noise.npz")["scores"]
        x=z[...,1,:40];v=z[...,0,:40]
        f=joint_contact(x,v);drop=v[...,1]-x[...,1]
        tags={key:value.all(2)for key,value in f.items()if key in ("force","task","joint")}
        tags["large"]=tags["joint"]&(drop>.01).all(2)
        stable={k:int(q.all(0).sum())for k,q in tags.items()}
        info=dict(root=root,parent=i,method=name,futures=len(SEQ))
        rows.append(dict(**info,**stable,passes_every_time=int(tags["joint"].all()),
             slide_mean_drop_N=drop.mean(),slide_worst_drop_N=drop.min(),burden_over5=int(f["over5"].any((0,2)).sum())))
        for a in range(3):
            weights.append(dict(**info,seed=43201+a,**{k:int(q[a].sum())for k,q in tags.items()}))
    export(out/"cases.csv",rows);export(out/"seeds.csv",weights)
    result(dict(rows=len(rows),parents=len(set((r["root"],r["parent"])for r in rows)),runs=calls,
           first_repeat=min(SEQ),last_repeat=max(SEQ),all_joint=sum(r["passes_every_time"]for r in rows)))
def plan():
    for g in ("lhgrid","lhconfirm"):verify_graph(g,True)
    files=SIGNATURE+("mx_lhconfirm.py",DIR/"lhconfirm/summary/done.json")
    tasks={"case"+str(j):Task("mx_lhstress.py",(root,i,name),files=files+(source(root,i)/"done.json",))
              for j,(root,i,name)in enumerate(witnesses())}
    assert tasks
    tasks["summary"]=Task("mx_lhstress.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":close_stress(out)
    else:repeat(int(key),int(sys.argv[2]),sys.argv[3],out)
