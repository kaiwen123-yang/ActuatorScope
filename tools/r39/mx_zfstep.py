"""Post-hoc mechanism diagnostic on one known failure. No other system is used in this program."""
from mx_zfcase import ROOT,PARENT,FCASE
from mx_zxtrial import *
from zf_retract import inspect,repair,verify_trials,feasible
FA=(.18,.36,.55,.72,.90)
REFS=("joint","no_response")
def plans_for(ctx,original,saved):
    table={"original":original["joint"]}
    for step in FA:table["turn_%.2f"%step]=saved*step
    for key in REFS:
        for factor in (.36,.65,1.):
            z=original[key]*factor
            if not feasible(verify_trials(ctx,z[None]).max(1))[0]:
                z=original[key].copy()
            for k in range(4):
                z,_=repair(ctx,z,inspect(ctx,z),(10,),.60)
            table["%s_%.2f"%(key,factor)]=z
            table["%s_%.2f_half"%(key,factor)]=z*.5
    names=list(table);u=np.stack(list(table.values()))
    status=feasible(verify_trials(ctx,u).max(1))
    return names,u,status
def lock(out):
    r,i=ROOT,PARENT;m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    old=np.load(verify(DIR/"zxtrial"/tag(r,i))/"legal.npz")["move"]
    change=np.load(verify(DIR/"zfcase/lock")/"commands.npz")["u"][:,9]
    n=ensemble("joint");prior=models("tangent");v=[];flags=[]
    for j,w in enumerate(ws):
        a,d=collect(s,m,w[0],r,i,0)
        ctx=compute(packet(a,d,n),prior)
        names,u,checks=plans_for(ctx,{k:old[j,TAGS.index(k)]for k in REFS},change[j])
        v.append(u);flags.append(checks)
    assert np.isfinite(v).all()
    np.savez(out/"offers.npz",z=v,legal=flags)
    result(dict(arms=names,root=r,i=i))
def grade(out):
    r,i=ROOT,PARENT
    p=dep("lock");names=json.loads((p/"result.json").read_text())["arms"]
    f=np.load(p/"offers.npz");u=f["z"]
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    old=np.load(verify(DIR/"zxtrial"/("act"+tag(r,i)))/"values.npz")["y"]
    b=old[:,:,:1];y=[];calls=0
    for j,w in enumerate(ws):
        cells=[]
        for rep in (0,1):
            for den in (2,4):
                memo={};q=[]
                for z in u[j]:
                    if z.tobytes()not in memo:
                        memo[z.tobytes()]=episode(s,m,w[0],r,i,0,wrap(z),sub=den,rep=rep)["y"];calls+=1
                    q.append(memo[z.tobytes()])
                cells.append(q)
        y.append(cells)
    v=np.stack(y);np.testing.assert_array_equal(v[:,:,0],old[:,:,TAGS.index("joint")])
    st=joint_contact(v,b);delta=v-b;rows=[];ranking=[]
    for j,name in enumerate(names):
        ok=st["joint"][:,:,j];effort=delta[:,:,j,16:]
        score=-delta[:,:,j,1].max();valid=bool(f["legal"][:,j].all())
        rows.append(dict(name=name,models_screened=int(f["legal"][:,j].sum()),cells=12,
         task=int(st["task"][:,:,j].sum()),complete=int(ok.sum()),large=int((ok&(-delta[:,:,j,1]>.01)).sum()),
         min_slide_N=score,min_full_N=-delta[:,:,j,0].max(),I5_A=effort[:,:,4].max(),
         other=int((np.delete(effort,4,axis=-1)>1.e-7).sum()),I5=int((effort[:,:,4]>1.e-7).sum())))
        ranking.append((int(valid),int(ok.sum()),score,-j))
    chosen=-max(ranking)[-1]
    np.savez(out/"grade.npz",actual=v,base=b,selection=u[:,chosen])
    export(out/"selected.csv",rows)
    result(dict(n=12,rules=len(names),scored=calls,chosen=names[chosen],posthoc=True))
def plan():
    f=FCASE+("mx_zfcase.py",DIR/"zfcase/lock/done.json")
    return {"lock":Task("mx_zfstep.py",("lock",),files=f),"score":Task("mx_zfstep.py",("grade",),("lock",))}
if __name__=="__main__":dict(lock=lock,grade=grade)[sys.argv[1]](Path(os.environ["MX_OUT"]))
