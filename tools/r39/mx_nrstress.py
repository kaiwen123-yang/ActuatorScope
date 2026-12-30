"""Apply fixed decision on 16 additional independent noise streams. Only preselected parents are audited."""
from mx_nrjoint import *
import csv
STRESS_FILES=SELECT_FILES+("mx_nrjoint.py","mx_nrresult.py",DIR/"nrresult/summary/done.json")
def selected():
    path=verify(DIR/"nrresult/summary")/"cases.csv"
    with path.open()as f:good=list(csv.DictReader(f))
    return sorted(set((int(q["root"]),int(q["parent"]))for q in good))
def frozen(root,i):
    v=np.load(verify(DIR/"nrtrial"/job(root,i,"d"))/"legal.npz")["moves"]
    ids=np.load(verify(DIR/"nrjoint"/f"s{root}")/"choices.npz")["ids"][i]
    won=[]
    with (verify(DIR/"nrresult/summary")/"cases.csv").open()as f:
        for row in csv.DictReader(f):
            if int(row["root"])==root and int(row["parent"])==i:won.append(row["method"])
    grouped={};moves=[]
    for k in list(dict.fromkeys(["primary",*won])):
        edit=np.stack([v[j,int(k=="blind"),ids[j,POLICIES.index(k)]]for j in range(3)])
        signature=edit.tobytes()
        if signature not in grouped:
            grouped[signature]=[];moves.append(edit)
        grouped[signature].append(k)
    return list(grouped.values()),moves,won
def run(root,i,r,out):
    s=sw_sample(root,i);m=load_control(["fuse"]);w=weigh()
    names,moves,won=frozen(root,i)
    trials=[];calls=0
    for j in range(3):
        density=[]
        for sub in (2,4):
            base=capture(s,m,w[j][0],root,i,np.zeros((44,6)),r,sub);calls+=1
            group=[base["scores"]];memo={}
            for motion in moves:
                v=motion[j];key=v.tobytes()
                if key not in memo:
                    z=capture(s,m,w[j][0],root,i,v,r,sub)
                    paired(base,z);memo[key]=z["scores"];calls+=1
                group.append(memo[key])
            density.append(group)
        trials.append(density)
    save(out/"scores.npz",y=np.array(trials))
    result(dict(calls=calls,root=root,parent=i,repeat=r))
def ix(k,r):return f"p{k}r{r}"
def close(out):
    rows=[];calls=0
    for k,(root,i)in enumerate(selected()):
        g,moves,won=frozen(root,i)
        paths=[dep(ix(k,r))for r in range(2,18)]
        y=np.stack([np.load(p/"scores.npz")["y"]for p in paths])
        calls+=sum(json.loads((p/"result.json").read_text())["calls"]for p in paths)
        base=y[:,:,:,0,:40]
        for j,names in enumerate(g,1):
            z=y[:,:,:,j,:40];delta=z-base;f=joint_contact(z,base)
            wins=f["joint"].all((1,2))
            rows.append(dict(root=root,parent=i,methods=" ".join(names),original_winners=" ".join(a for a in names if a in won),
               futures=len(y),force=int(f["force"].all((1,2)).sum()),task=int(f["task"].all((1,2)).sum()),
               joint=int(wins.sum()),large=int((wins&(delta[...,1]<-.01).all((1,2))).sum()),
               worst_slide_gain_N=float(-delta[...,1].max()),mean_slide_gain_N=float(-delta[...,1].mean()),
               rms_failed=int((delta[...,16:28]>DRY).any((1,2,3)).sum()),peak_failed=int((delta[...,28:40]>DRY).any((1,2,3)).sum())))
    export(out/"scores.csv",rows)
    result(dict(roots=TEST,systems=len(selected()),unique_plans=len(rows),calls=calls,extra=16))
def plan():
    verify_graph("nrresult",True)
    tasks={ix(k,r):Task("mx_nrstress.py",(root,i,r),files=STRESS_FILES+(DIR/"nrtrial"/job(root,i,"d")/"done.json",
            DIR/"nrjoint"/f"s{root}"/"done.json"))for r in range(2,18)for k,(root,i)in enumerate(selected())}
    tasks["summary"]=Task("mx_nrstress.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(*map(int,sys.argv[1:]),out)
