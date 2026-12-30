"""Rebuild substep peak envelopes, preserve exact past, compare archived and new futures."""
from nr_energy import *
REPS=tuple(range(34))
def work(c,j,r,out):
    root,i=CASES[c];names,moves,cmd,picks=case_menu(root,i)
    s=sw_sample(root,i);w=weigh()[j][0];m=load_control(["fuse"])
    y=[];parts=[];gaps=[]
    for sub in (2,4):
        base=capture(s,m,w,root,i,moves[j,0],r,sub)
        if sub==2:np.testing.assert_array_equal(base["cmd"][:25],cmd[j])
        q=[base["scores"]];d=[]
        for z in moves[j,1:]:
            x=capture(s,m,w,root,i,z,r,sub)
            a,b=paired(base,x)
            d.append(a);gaps.append(b);q.append(x["scores"])
        y.append(q);parts.append(d)
    save(out/"v.npz",y=np.array(y),detail=np.array(parts))
    result(dict(case=c,j=j,r=r,err=np.max(gaps,0).tolist()))

def job(c,j,r):return f"case{c}_{j}_{r}"
def collect(out):
    rows=[];analysis=[];axes=[];gaps=[];agreed=0;cnt=0
    for c,(root,i)in enumerate(CASES):
        names,mv,cmd,picks=case_menu(root,i)
        v=[]
        for j in range(3):
            z=[]
            for r in REPS:
                p=dep(job(c,j,r));gaps.append(json.loads((p/"result.json").read_text())["err"])
                z.append(dict(np.load(p/"v.npz")))
            v.append(pack(z))
        table=pack(v);y=table["y"];d=table["detail"]
        select=[2,2,2]if not c else [3,1,2]
        assert np.array_equal(picks[:,0 if not c else 2],[8,8,8]if not c else [4,3,1])
        for j in range(3):
            if c==0:
                old=np.load(verify(DIR/"lhgrid/t27")/"actual.npz")["y"][j]
                ix=[GRID_NAMES.index(k)for k in names]
            else:
                old=np.load(verify(DIR/"lhconfirm/t4040052_0")/"eval.npz")["y"][j]
                ix=[("stay","margin","wide","free","smooth").index(k)for k in names]
            np.testing.assert_array_equal(y[j,:2],old[:,:,ix,:]);agreed+=20
        # The original diagnostic used repeats 2..17. Verify its entire paired outcomes.
        for k in range(10):
            dr=verify(DIR/"lhstress"/("case"+str(k)))
            meta=json.loads((dr/"result.json").read_text())
            if (meta["root"],meta["parent"])!=(root,i):continue
            stored=np.load(dr/"noise.npz")["scores"]
            a=np.stack([y[j,2:18,:,[0,select[j]if meta["method"]=="robust"else names.index(meta["method"])],:].transpose(1,2,0,3)for j in range(3)])
            np.testing.assert_array_equal(stored,a);cnt+=int(np.prod(a.shape[:-1]))
        for pos,name in enumerate((*names[1:],"chosen"),1):
            idx=select if name=="chosen"else [pos]*3
            q=np.stack([y[j,:,:,k]for j,k in enumerate(idx)])
            field=np.stack([d[j,:,:,k-1]for j,k in enumerate(idx)])
            b=y[:,:,:,0];diff=q-b
            flags=joint_contact(q[...,:40],b[...,:40]);diag=diagnostic(field,b,q)
            for title,sl in (("original",slice(0,2)),("old16",slice(2,18)),("new16",slice(18,34))):
                tag=dict(root=root,parent=i,method=name,part=title)
                ok=flags["joint"][:,sl].all((0,2))
                rows.append(dict(**tag,n=len(ok),force=int(flags["force"][:,sl].all((0,2)).sum()),
                   task=int(flags["task"][:,sl].all((0,2)).sum()),joint=int(ok.sum()),
                   large=int((ok&(diff[:,sl,:,1]<-.01).all((0,2))).sum()),slide_gain_N=-diff[:,sl,:,1].mean(),
                   peak_fail=int((diff[:,sl,:,28:40]>DRY).any((0,2,3)).sum()),
                   rms_fail=int((diff[:,sl,:,16:28]>DRY).any((0,2,3)).sum())))
                for t,key in enumerate(QTY):
                    cols=slice(t*6,t*6+6)
                    e=field[:,sl,:,cols,:];a={k:v[:,sl,:,cols]for k,v in diag.items()}
                    analysis.append(dict(**tag,quantity=key,entries=a["rms_up"].size,
                       **{k:int(v.sum())for k,v in a.items()},coarse_errors=int((a["rms_up"]!=a["pooled"]).sum()),
                       mean_cross=e[...,0].mean(),response=e[...,1].mean(),switch_extra=e[...,3].mean()))
                    for u in range(6):
                        p=e[...,u,:];v={k:m[...,u]for k,m in a.items()}
                        axes.append(dict(**tag,quantity=key,axis=u+1,entries=p[...,0].size,
                                  **{k:int(b0.sum())for k,b0 in v.items()},
                                  worst_rms=diff[:,sl,:,16+6*t+u].max(),worst_peak=diff[:,sl,:,28+6*t+u].max()))
    for k,items in (("scores",rows),("energy",analysis),("axes",axes)):export(out/(k+".csv"),items)
    result(dict(roots=CASES,matched_original=agreed,matched_stress=cnt,seeds=3,repeat=len(REPS),
        runs=2*3*len(REPS)*2*5,errors=np.max(gaps,0).tolist()))
def plan():
    verify_graph("lhstress",True)
    x={job(c,j,r):Task("mx_nrcases.py",(c,j,r),files=SRC_NR+(source(*CASES[c])/"done.json",))
       for r in REPS for c in (0,1)for j in range(3)}
    x["summary"]=Task("mx_nrcases.py",("summary",),tuple(x))
    return x
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":collect(out)
    else:work(*map(int,sys.argv[1:]),out)
