"""Use only the selected preparation's observations for its price and action."""
from mx_tac import FILES as POLICY,controller
from tac_policy import DECISIONS,prepare,select,current
from mx_tadplan import F,POP,SPEC,ALT,DIR,TOP,Task,tag,verify,dep,result,export,Path,os,sys,np,json
from mx_trfit import seed
FILES=tuple(dict.fromkeys(F+POLICY+("mx_tadpick.py","mx_tadexec.py","mx_tac.py","mx_tadplan.py",
   TOP/"experiments/r39/tad_score.md",DIR/"tadplan/summary/done.json",DIR/"tac/summary/done.json")))
def bank(r,i):
    return verify(DIR/"tadplan"/tag(r,i))/"plans.npz"
def plan():
    q={tag(r,i):Task("mx_tadpick.py",(r,i),files=FILES+(DIR/"tadplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_tadpick.py",("summary",),tuple(q));return q
def locked(d,p,m,audit):
    idx,price,gap=select(d["pre"],d["context"],d["features"],p,m,audit)
    assert gap<2.e-4
    for k in range(2):
        ids=idx[k::2,:,0]
        np.testing.assert_array_equal(ids,np.broadcast_to(ids[0],ids.shape))
    for l,name in enumerate(DECISIONS):
        if name.endswith("_mask"):
            for u in (0,1,4,5):np.testing.assert_array_equal(idx[u,l],idx[u+2,l])
    # When early and matched masked decisions are paired, their initial action must be identical.
    for a,b in (("joint","active_mask"),("neutral","neutral_mask"),("natural","natural_mask")):
        np.testing.assert_array_equal(idx[:,DECISIONS.index(a),0],idx[:,DECISIONS.index(b),0])
    if audit:
        # Corrupt every non-selected context and verify no other history is used.
        j=DECISIONS.index("joint")
        x=np.zeros_like(d["context"]);z=np.zeros_like(d["features"])
        l=np.arange(len(idx));u=idx[:,j,0]
        x[l,u,1]=d["context"][l,u,1]
        z[l,u,1]=d["features"][l,u,1]
        altered=select(d["pre"],x,z,p,m,False)
        np.testing.assert_array_equal(altered[0][:,j],idx[:,j])
        np.testing.assert_array_equal(altered[1][:,j],price[:,j])
    return idx,price,gap
def grade(out):
    arrays=[];checks=[]
    for r,i in POP:
        p=dep(tag(r,i));checks.append(json.loads((p/"result.json").read_text()))
        with np.load(p/"choice.npz")as f:arrays.append(f["index"])
    x=np.stack(arrays);q=[]
    for j,k in enumerate(DECISIONS):
        a=x[:,:,j]
        q.append(dict(method=k,parents=len(POP),cells=len(POP)*8,any_probe=int((a[:,:,0]>0).any(1).sum()),
              positive=int((a[:,:,0]==1).sum()),negative=int((a[:,:,0]==2).sum()),
              chosen_stay=int((a[:,:,2]==0).sum()),chosen_plain=int((a[:,:,2]==1).sum()),
              chosen_stops=int((a[:,:,2]==2).sum()),chosen_effort=int((a[:,:,2]==3).sum()),
              chosen_both=int((a[:,:,2]==4).sum()),differs=int((a[:,:,2]!=a[:,:1,2]).any(1).sum())))
    export(out/"counts.csv",q)
    result(dict(n=len(POP),count=int(np.prod(x.shape[:-1])),single_gap=max(z["gap"]for z in checks)))
if __name__=="__main__":
    seed(95712);out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(bank(r,i))as f:d={k:f[k]for k in ("pre","context","features")}
        idx,price,g=locked(d,*controller(),i<3)
        np.savez(out/"choice.npz",index=idx,score=price)
        result(dict(root=r,parent=i,gap=g))
