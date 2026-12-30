"""Bind the 108 development recordings to both verified inventories, retain missing-label sentinels."""
from jx_omx import *
import os

def prepare(out):
    count=audit_data()
    data,labels=pack_omx()
    save(out/"sensors.npz",**data)
    cases=[]
    for part in ("train","dev"):
        mask=(data["rec"]<96)if part=="train"else (data["rec"]>=96)
        save(out/(part+".npz"),**{k:v[mask]for k,v in labels.items()})
        valid=mask&~labels["free"];common=0
        for i in np.unique(data["rec"][valid]):
            common+=int((data["rec"]==i).sum())-16
        cases.append(dict(split=part,records=int(len(set(data["rec"][mask]))),rows=int(mask.sum()),
                     tagged=int(valid.sum()),reference=int((mask&labels["free"]).sum()),matched=common))
    assert cases[1]["matched"]==3538 and cases[0]["matched"]==28649
    result(dict(verified=count,source=PIN,counts=cases,force_reference="unmeasured",test_opened=False))
def plan():
    return {"prepare":Task("mx_jxomxdata.py",files=OMX_FILES+tuple(MIRROR/k for k in manifest()))}
if __name__=="__main__":prepare(Path(os.environ["MX_OUT"]))
