"""Error attribution for original and new risk heads on identical deployed slots.
Right and wrong switches are evaluated only from the independently recorded true wave pairs.
"""
from mx_nrjoint import *
from mx_flow import summary
def stage(root):
    out=[]
    for i in range(N):
        with np.load(verify(DIR/"nrtrial"/job(root,i,"t"),False)/"truth.npz")as v:
            out.append(dict(y=v["y"][:,:,:,0],x=v["terms"][:,:,:,0]))
    return pack(out)
def evaluate(root,out):
    a=stage(root);y=a["y"][...,:40];x=a["x"]
    d=dict(np.load(verify(DIR/"nrjoint"/f"s{root}")/"choices.npz"))
    pred=d["table"].transpose(2,1,0,3,4)
    assert pred.shape==(N,3,len(PANEL),10,24)
    use=d["valid"][:,:,None,None,:,None]
    diff=y[...,16:40]-y[...,:1,16:40];up=diff>DRY
    threshold=DRY*(y[...,16:28]+y[...,:1,16:28])
    old=np.concatenate((x[...,0]>threshold,x[...,2]>DRY),-1)
    exact=np.concatenate((x[...,0]+x[...,1]>threshold,x[...,2]+x[...,3]>DRY),-1)
    np.testing.assert_array_equal(exact,up)
    assert not (old&~up).any()
    secondary=up&~old
    raw=pred[:,:,0,None,None,:,:]>.32;parts=pred[:,:,2,None,None,:,:]>.32
    items=[]
    for j in range(24):
        def count(v):return int((v[...,j]&use[...,0]).sum())
        onset=up&use
        neg=~up&use
        for label,region in (("primary",up&old),("additional",secondary),("no_rise",~up)):
            a0=region&use
            old_bad=(~raw if label!="no_rise"else raw)
            new_bad=(~parts if label!="no_rise"else parts)
            delta=abs(diff)
            items.append(dict(root=root,kind=label,quantity=("current_rms","shaft_rms","current_peak","shaft_peak")[j//6],
                   axis=j%6+1,n=count(a0),lh_error=count(a0&old_bad),nr_error=count(a0&new_bad),
                   corrected=count(a0&old_bad&~new_bad),introduced=count(a0&~old_bad&new_bad),
                   lh_error_size=float((delta*(a0&old_bad))[...,j].sum()),nr_error_size=float((delta*(a0&new_bad))[...,j].sum())))
    export(out/"axis.csv",items)
    rows=[]
    for label in ("primary","additional","no_rise"):
        for k in ("current_rms","shaft_rms","current_peak","shaft_peak"):
            r=[v for v in items if v["kind"]==label and v["quantity"]==k]
            s={t:sum(v[t]for v in r)for t in ("n","lh_error","nr_error","corrected","introduced","lh_error_size","nr_error_size")}
            rows.append(dict(root=root,kind=label,quantity=k,**s))
    export(out/"group.csv",rows);result(dict(root=root,n=N,active=int(d["valid"].sum())))
def close():
    import csv
    for filename in ("group","axis"):
        rows=[]
        for k in TEST:
            with (dep(str(k))/(filename+".csv")).open()as f:rows.extend(csv.DictReader(f))
        export(Path(os.environ["MX_OUT"])/(filename+".csv"),rows)
    ref=verify(DIR/"nrresult/summary")
    with (ref/"risk.csv").open()as f:table=list(csv.DictReader(f))
    for root in TEST:
        for k in ("lh","parts"):
            row=next(r for r in table if int(r["root"])==root and r["method"]==k)
            for key,flag in (("missed",False),("false_count",True)):
                values=[a for a in rows if int(a["root"])==root and (a["kind"]=="no_rise")==flag]
                got=sum(int(r["lh_error"if k=="lh"else"nr_error"])for r in values)
                assert got==int(row[key]),(k,got,key)
    result(dict(roots=TEST,checks=8))
def plan():
    verify_graph("nrresult",True)
    files=SELECT_FILES+("mx_nrjoint.py","mx_nrresult.py",DIR/"nrresult/summary/done.json")
    jobs={str(k):Task("mx_nrerrors.py",(k,),files=files+(DIR/"nrjoint"/f"s{k}/done.json",))for k in TEST}
    jobs["summary"]=Task("mx_nrerrors.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":close()
    else:evaluate(int(sys.argv[1]),Path(os.environ["MX_OUT"]))
