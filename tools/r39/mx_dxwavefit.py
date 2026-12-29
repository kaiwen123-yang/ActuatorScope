"""Hold training population, order, seed and optimizer fixed. Change one intervention in 1024 parents."""
from dx_wavefit import *

def audit_replace():
    x,t,_=load_duet("train")
    changed=pick_ids()
    keep=np.ones(len(t["state"]),bool);keep[changed]=False
    largest=[]
    for style in W_TRAIN:
        q,h=replace_train(style)
        for a,b in ((x,q),(t,h)):
            for key in a:
                np.testing.assert_array_equal(a[key][:,0],b[key][:,0])
                np.testing.assert_array_equal(a[key][keep],b[key][keep])
        largest.append(float(np.max(abs(h["state"][changed]-t["state"][changed]))))
        del q,h
    result(dict(replaced=len(changed),unaltered=int(sum(keep)),original_trajectories=len(keep)*2,max_difference=largest))

def plan():
    for k in ("dxwaves","dxduofit"):verify_graph(k,True)
    jobs={"audit":Task("mx_dxwavefit.py",("audit",),files=W_FIT)}
    for v in W_TRAIN:
        jobs["lin_"+v]=Task("mx_dxwavefit.py",("lin",v),("audit",),gpu=3100)
    for seed in PSEED:
        for kind in MEMORIES:
            for v in W_TRAIN:
                jobs[job_wave(v,kind,seed)]=Task("mx_dxwavefit.py",("train",v,kind,seed),("audit",),gpu=4900)
    jobs["summary"]=Task("mx_dxwavefit.py",("summary",),tuple(jobs))
    return jobs

def record_fit():
    report={k:json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])}
    training=[q for k,q in report.items()if k not in ("audit","lin_plateau","lin_smooth")]
    assert len(training)==36
    assert all(q["steps"]==3072 and q["parents"]==4096 for q in training)
    result(report)

if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="audit":audit_replace()
    elif op=="lin":train_linear(sys.argv[2],out)
    elif op=="summary":record_fit()
    else:train_alternative(Duo,input_loader(sys.argv[2]),sys.argv[3],int(sys.argv[4]),out)
