"""Independent closed-loop decomposition of point estimates, control error and within-packet variation."""
from mx_dxphasecal import *

P_CHECK=4019002
P_N=96
P_B=2
P_MODES=tuple(("fixed",m,False)for m in Q_NAMES)+tuple(("tuned",m,False)for m in Q_NAMES)+tuple(
     ("tuned",m,True)for m in ("local","gate_linked","dynamic","mixed"))
P_CODES=tuple(f"{tag}_{name}"+("_scale"if comp else "")for tag,name,comp in P_MODES)
P_FILES=PC_FILES+("mx_dxphasecal.py",DIR/"dxphasecal/summary/done.json",DIR/"dxphasecal/weights/done.json")
P_PAIRS=(("tuned_dynamic","tuned_attention"),("tuned_dynamic","tuned_gate_linked"),
         ("tuned_dynamic","tuned_ridge_split"),("tuned_dynamic","tuned_plain"),("tuned_dynamic","tuned_local"),
         ("tuned_dynamic","tuned_static"),("tuned_mixed","tuned_local"),("tuned_mixed","tuned_dynamic"),
         ("tuned_dynamic_scale","tuned_local_scale"),("tuned_mixed_scale","tuned_local_scale"),
         ("tuned_gate_linked","tuned_local"),("fixed_truth","fixed_local"),("tuned_truth","tuned_local"),
         ("tuned_future","tuned_truth"),("tuned_dynamic","tuned_truth"),("fixed_dynamic","fixed_truth"),
         ("fixed_dynamic","fixed_local"),("fixed_gate_linked","fixed_truth"),
         *((f"tuned_{k}",f"fixed_{k}")for k in Q_NAMES))

def phase_eval(first,out):
    config=json.loads((verify(DIR/"dxphasecal/summary")/"result.json").read_text())["settings"]
    weights=read_models(verify(DIR/"dxphasecal/weights"))
    totals=[];executed=0
    for i in range(first,first+P_B):
        tr,z,j=phase_trial(P_CHECK,i,False)
        for name in Q_MODES:
            c=phase_condition(tr,P_CHECK,i,name)
            for sub in (2,4):
                seen={};a=[]
                for tag,k,scale in P_MODES:
                    settings=BASE_GAINS if tag=="fixed"else tuple(config[k]["gains"])
                    code=k,scale,settings
                    if code not in seen:
                        seen[code]=operate_phase(tr,z,j,c,k,settings,weights,sub,scale)
                        executed+=1
                    a.append(seen[code])
                totals.append(np.stack(a))
            print(i,name,flush=True)
        plant.robot.cache_clear()
    y=np.stack(totals).reshape(P_B,len(Q_MODES),2,len(P_CODES),50)
    assert np.isfinite(y).all()
    save(out/"all.npz",v=y)
    result(dict(first=first,executed=executed,logical=int(np.prod(y.shape[:-1]))))

def sections_phase(x):
    for j,m in enumerate(Q_MODES):yield m,x[:,j:j+1]
    yield "all",x
    yield "electrical",x[:,[2,3]]
    idx=np.arange(len(x));yield "familiar",x[idx%4<2]
    yield "novel",x[idx%4>=2];yield "spatial",x[(idx//4)%3==2]
    yield "linear",x[(idx//4)%3==0];yield "stiffen",x[(idx//4)%3==1]

def finish_phase(out):
    dirs=[dep(f"p{i}")for i in range(0,P_N,P_B)]
    notes=[json.loads((p/"result.json").read_text())for p in dirs]
    Y=np.concatenate([np.load(p/"all.npz")["v"]for p in dirs])
    auxiliary=list(Q_FIELDS)
    rows=[];tests=[];lines=[]
    for group,x in sections_phase(Y):
        for basis in ("fixed_static","tuned_local_scale"):
            b=x[:,:,:,P_CODES.index(basis),:40]
            for j,k in enumerate(P_CODES):
                a=x[:,:,:,j]
                flags=joint_contact(a[...,:40],b)
                stats={q:int(t.any(2).sum())if q in ("burden","over5")else int(t.all(2).sum())for q,t in flags.items()}
                v=a.mean((0,1,2));m=dict(zip(NAMES_C,v[:16]))
                m.update(dict(zip(auxiliary,v[40:])))
                if k.endswith("future"):
                    for key in ("estimated_slide_N","estimated_all_N","gain_factor","estimated_bias_N","measured_tracking_N"):m[key]=""
                # These describe average per-condition squared components and sum exactly to the squared criterion.
                e2=np.square(a[...,0]).mean();p2=np.square(a[...,40]).mean();u2=np.square(a[...,41]).mean()
                assert abs(e2-p2-u2)<1.e-8
                rows.append(dict(group=group,method=k,baseline=basis,n=len(x),
                    conditions=x.shape[1]*len(x),privileged=int(k.endswith(("truth","future"))),**stats,**m,
                    utility=preference(a).mean(),peak_worst=a[...,4].max(),
                    whole_mean_square=e2,between_square=p2,within_square=u2,density_gap=abs(a[:,:,0,0]-a[:,:,1,0]).max()))
        if group not in ("all","steady","electrical","varying","servo","feedback_sensor","spatial"):continue
        for k,m in P_PAIRS:
            a,b=(x[:,:,:,P_CODES.index(p)]for p in (k,m))
            for j in (0,1,3,4,40,41,-1):
                if j<0:d=preference(a)-preference(b);metric="utility"
                else:
                    d=(a-b)[...,j]
                    metric=NAMES_C[j]if j<16 else auxiliary[j-40]
                tests.append((dict(group=group,method=k,base=m,metric=metric),d.mean((1,2))))
    for tag,d in tests:
        pad=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        lines.append(dict(**tag,n=len(d),delta=d.mean(),lo=d.mean()-pad,hi=d.mean()+pad,lower=int(sum(d<0.))))
    export(out/"scores.csv",rows)
    export(out/"contrasts.csv",lines)
    result(dict(seed=P_CHECK,n=P_N,profiles=Q_MODES,methods=P_CODES,tests=len(tests),
           logical=sum(v["logical"]for v in notes),executed=sum(v["executed"]for v in notes)))

def plan():
    verify_graph("dxphasecal",True)
    jobs={f"p{i}":Task("mx_dxphasetest.py",(i,),files=P_FILES)for i in range(0,P_N,P_B)}
    jobs["summary"]=Task("mx_dxphasetest.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":finish_phase(out)
    else:phase_eval(int(op),out)
