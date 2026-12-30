"""Fixed-action density checks on the KV repeat cohort and a new locked cohort.
The independent scorer only reads signed proposals. No labels returned to the proposal process.
"""
from lh_space import *
from mx_flow import summary
from mx_kvmatch import K_ROOT
from mx_kvcauses import CHOICES
COHORTS={"same":K_ROOT,"fresh":4040021}
N=72
TRIAL_FILES=SPACE_FILES+("mx_lhpool.py",DIR/"lhpool/summary/done.json",DIR/"kvmatched/summary/done.json")
def tag(section,i,step):return step+section+str(i)
def design(section,i,out):
    w=weigh();m=load_control(["fuse"])
    root=COHORTS[section];s=sw_sample(root,i)
    d=pack([make(s,m,group[0],root,i)for group in w])
    if section=="same":
        kv=np.load(verify(DIR/f"kvmatch/d{i}")/"d.npz")
        np.testing.assert_array_equal(d["cmd"][:,:20],kv["cmd"][:,0])
        for j,h in enumerate(d["hyp"]):
            np.testing.assert_array_equal(d["moves"][j,:4],kv["table"][j,0,h])
            np.testing.assert_allclose(d["gain"][j,1:4],kv["gain"][j,0,h],rtol=0.,atol=1.e-12)
    assert all(np.isfinite(t).all()for t in d.values())
    save(out/"legal.npz",**d)
    result(dict(root=root,i=i,seeds=len(w),original_parity=9 if section=="same"else 0))
def assess(section,i,out):
    w=weigh();m=load_control(["fuse"])
    root=COHORTS[section];s=sw_sample(root,i)
    d=dict(np.load(dep(tag(section,i,"d"))/"legal.npz"))
    rows=[];runs=0;compared=0;switches=0
    for j,b in enumerate(w):
        v=[]
        for rep in (0,1):
            for sub in (2,4):
                y=[];active=[];memo={}
                for k,move in enumerate(d["moves"][j]):
                    token=move.tobytes()
                    if token not in memo:
                        a=episode(s,m,b[0],root,i,rep,sub,forced=move)
                        runs+=1
                        if not k:
                            base=a
                            if sub==2:np.testing.assert_array_equal(a["cmd"][:25],d["cmd"][j])
                            if not rep and sub==4:switches+=int(a["flags"][0]!=d["hyp"][j])
                        else:
                            np.testing.assert_array_equal(a["cmd"][:25],base["cmd"][:25])
                            np.testing.assert_array_equal(a["proof"],base["proof"]);compared+=1
                        memo[token]=a["y"],abs(a["cmd"]-base["cmd"]).max()>1.e-10
                    y.append(memo[token][0]);active.append(memo[token][1])
                v.append(dict(y=np.stack(y),active=np.array(active)))
        rows.append({k:t.reshape(2,2,*t.shape[1:])for k,t in pack(v).items()})
    a=pack(rows)
    if section=="same":
        old=np.load(verify(DIR/f"kvmatch/t{i}")/"t.npz")["y"][:,:,:,0,:]
        np.testing.assert_array_equal(a["y"][:,:,:,0].transpose(1,2,0,3),old)
    assert np.isfinite(a["y"]).all()
    save(out/"actual.npz",**a)
    result(dict(i=i,runs=runs,prefix=compared,switches=switches))
def grade(out):
    rows=[];split={}
    for section,root in COHORTS.items():
        d=[dep(tag(section,i,"t"))for i in range(N)]
        q=[json.loads((p/"result.json").read_text())for p in d]
        split[section]=dict(root=root,parents=N,logical=N*len(MENU)*3*4,
            **{k:sum(t[k]for t in q)for k in ("runs","prefix","switches")})
        y=pack([dict(np.load(p/"actual.npz"))for p in d])["y"][...,:40]
        assert y.shape==(N,3,2,2,len(MENU),40)
        flags=joint_contact(y,y[...,:1,:])
        masks={k:v.all(3)for k,v in flags.items()if k in ("force","task","joint")}
        masks["large"]=masks["joint"]&((y-y[...,:1,:])[...,1]<-.01).all(3)
        for key,value in masks.items():
            for name,idx in [("original",np.arange(1,4)),("expanded",np.arange(1,len(MENU)))]+[(k,[j])for j,k in enumerate(MENU)if j]:
                v=value[...,idx]
                # One causal proposal may be different across model seeds, not across futures.
                robust=v.all(2).any(-1)
                rows.append(dict(set=section,metric=key,menu=name,n=N,
                     per_future=int(v.any(-1).sum()),both_given_seed=int(robust.sum()),
                     some_seed=int(robust.any(-1).sum()),independent_seeds=int(robust.all(-1).sum()),
                     common_slot=int(v.all((1,2)).any(-1).sum())))
    export(out/"ceiling.csv",rows)
    result(dict(menu=MENU,cohorts=split))
def plan():
    for p in ("lhpool","kvmatched"):verify_graph(p,True)
    tasks={}
    for section in COHORTS:
        for i in range(N):
            extra=tuple(DIR/f"kvmatch/{k}{i}/done.json"for k in ("d","t"))if section=="same"else()
            tasks[tag(section,i,"d")]=Task("mx_lhmulti.py",("d",section,i),files=TRIAL_FILES+extra)
    for i in range(N):
        for section in COHORTS:
            tasks[tag(section,i,"t")]=Task("mx_lhmulti.py",("t",section,i),(tag(section,i,"d"),))
    tasks["summary"]=Task("mx_lhmulti.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":grade(out)
    elif key=="d":design(sys.argv[2],int(sys.argv[3]),out)
    else:assess(sys.argv[2],int(sys.argv[3]),out)
