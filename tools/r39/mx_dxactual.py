"""Correct the meaning of 'changed' without editing completed jobs or any measured outcome."""
import csv
from mx_dxtouchctl import *

PHYSICAL=np.r_[0:7,9:12,13:40]  # exclude reporter error and requested-choice count

def plan():
    verify_graph("dxtouchctl",True)
    return {"summary":Task("mx_dxactual.py",files=CLOSE_FILES+("mx_dxtouchctl.py",DIR/"dxtouchctl/summary/done.json"))}

def main(out):
    folder=verify(DIR/"dxtouchctl/summary")
    old=list(csv.DictReader((folder/"control.csv").open()))
    arrays=[dict(np.load(verify(DIR/"dxtouchctl"/f"p{i}")/"closed.npz"))for i in range(0,CTN,CTCH)]
    data=np.concatenate([a["metrics"]for a in arrays])
    choices=np.concatenate([a["action"]for a in arrays])
    m=dict(group_mask(data));c=dict(group_mask(choices))
    fixed=[];rec=[]
    for t in old:
        k=t["policy"];j=ALL_CTL.index(k)
        a=m[t["group"]];ref=ALL_CTL.index(t["base"])
        v=a[:,:,:,j];b=a[:,:,:,ref]
        x=joint_contact(v,b)
        for name,d in x.items():
            y=d.any(2)if name in ("burden","over5")else d.all(2)
            assert int(y.sum())==int(t[name])
        delta=(v-b)[...,PHYSICAL]
        changed=(abs(delta)>1.e-10).any((2,3))
        selected=(c[t["group"]][:,:,:,j]!=0).any((2,3))
        if k in ACTION_CTL:
            assert not np.any(abs(delta[~selected])>1.e-10)
            assert np.array_equal(changed,selected)
        item=dict(t,changed=int(changed.sum()),explicit_action=int(selected.sum())if k in ACTION_CTL else "")
        if int(t["changed"])!=item["changed"]:
            fixed.append(dict(group=t["group"],method=k,old=int(t["changed"]),new=item["changed"]))
        rec.append(item)
    export(out/"control.csv",rec)
    export(out/"corrected.csv",fixed)
    result(dict(rows=len(rec),updated=len(fixed),excluded=[7,8,12],checks="all six control counters verified",
                parents=CTN,seed=CTROOT,methods=list(ACTION_CTL)))

if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
