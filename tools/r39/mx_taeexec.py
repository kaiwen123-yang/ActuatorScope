"""Open the actual executions only after all A calculations are final."""
from mx_taeplan import FILES,POP,DIR,Task,tag,verify,dep,result,export,Path,np,json,os,sys,SPEC
from tae_control import execute,LABELS,plant
from tt_columns import statistics
from tc_score import paired
NAMES=LABELS
TESTS=(("active","tracking"),("active","active_masked"),("seek_seen","standard_seen"),
       ("active","wait_seen"),("active","standard_seen"),("active","sham_seen"),
       ("tracking","tracking_masked"),("seek_seen","reverse_seen"),("standard_seen","standard_masked"),
       ("small_seen","standard_seen"),("sham_seen","standard_seen"),("wait_seen","wait_masked"))
ERRORS=("gain_pp","q0_mrad","w0_mrad","i0_mA","torque0_mNm","load0_N",
       "q_mrad","w_mrad","i_mA","torque_mNm","load_N")
def plan():
    f=FILES+(DIR/"taeplan/summary/done.json",)
    q={tag(r,i):Task("mx_taeexec.py",(r,i),files=f+(DIR/"taeplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_taeexec.py",("summary",),tuple(q))
    return q
def evaluate(r,i,a,group="dev",spec=SPEC):
    z=[];e=[];s=[];calls=0;gap=0.
    for j,(h,rep,den)in enumerate(spec):
        y,q,p,n,g=execute(r,i,h,den,rep,{k:v[j]for k,v in a.items()},group)
        z.append(y);e.append(q);s.append(p);calls+=n;gap=max(gap,g)
    plant.robot.cache_clear()
    return dict(y=np.stack(z),err=np.stack(e),spent=np.stack(s)),dict(root=r,parent=i,calls=calls,gap=gap)
def score(y,e,s,pop=POP):
    assert np.isfinite(e).all()
    q=statistics(y,NAMES,pop,TESTS,4)
    q["accuracy"]=[];q["effects"]=[];q["gain"]=[]
    actual=e.mean(1)
    roots,_=np.array(pop).T;I=np.arange(len(pop))
    for j,k in enumerate(NAMES[1:]):
        q["accuracy"].append(dict(method=k,parents=len(pop),blocked=int(s[:,:,j,0].any(1).sum()),
             blocked_high=int(s[:,:,j,1].any(1).sum()),**dict(zip(ERRORS,actual[:,j].mean(0)))))
    for a,b in TESTS:
        x=actual[:,NAMES.index(b)-1]-actual[:,NAMES.index(a)-1]
        for j,k in enumerate(ERRORS):
            v=paired(x[:,j],I,roots,True)
            q["effects"].append(dict(left=a,right=b,metric=k,**v))
    for what,fullname in (("tracking","tracking_masked"),("active","active_masked")):
        v=actual[:,NAMES.index(fullname)-1]-actual[:,NAMES.index(what)-1]
        for j,k in enumerate(ERRORS):
            q["gain"].append(dict(method=what,observation=k,gain=v[:,j].mean()))
    a,b,c,d=[actual[:,NAMES.index(k)-1]for k in ("active","active_masked","tracking","tracking_masked")]
    x=(b-a)-(d-c)
    for j,k in enumerate(ERRORS):
        q["effects"].append(dict(left="benefit_active",right="benefit_tracking",metric=k,**paired(x[:,j],I,roots,True)))
    return q
def report(out):
    a=[];c=[]
    for r,i in POP:
        p=dep(tag(r,i))
        with np.load(p/"record.npz")as f:a.append(dict(f))
        c.append(json.loads((p/"result.json").read_text()))
    y,e,s=(np.stack([v[k]for v in a])for k in ("y","err","spent"))
    for k,v in score(y,e,s).items():export(out/(k+".csv"),v)
    result(dict(n=len(POP),logical=len(POP)*len(SPEC)*13,executed=sum(z["calls"]for z in c),gap=max(z["gap"]for z in c)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(verify(DIR/"taeplan"/tag(r,i))/"action.npz")as f:a=dict(f)
        v,c=evaluate(r,i,a)
        np.savez(out/"record.npz",**v);result(c)
