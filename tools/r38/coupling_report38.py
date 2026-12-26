"""Keep per-joint RMS and whole-record RMS in separate columns, and reconcile their units."""
import csv
import numpy as np
from core38 import DOC,load,read,sha,write,SEEDS
from coupling38 import PLACE,MODES,signals,signature
from records38 import STORE
from training_report38 import emit


def table(name):
    with (STORE/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def run():
    files=read(PLACE/"locked.json")
    assert files["source"]==signature() and len(files["files"])==13
    x,target,rec,groups=signals("validation")
    output=[]
    axis=table("coupling")
    assert len(axis)==1152
    for j,(name,h) in enumerate(sorted(files["files"].items())):
        assert sha(PLACE/name)==h
        v=load(PLACE/name)
        take=v.pop("index")
        for r in np.unique(rec[take]):
            mask=rec[take]==r
            label=target[take][mask,None]
            split="all" if j==0 else "omit_family"
            for model,keys in [("linear",["ridge"]),("mlp",list(map(str,SEEDS)))]:
                errors=np.stack([v[k][mask]-label for k in keys])
                per_record=np.sqrt(np.mean(errors**2,axis=(1,3))).mean(0)
                per_axis=np.sqrt(np.mean(errors**2,axis=1)).mean(0)
                for a,mode in enumerate(MODES):
                    rows=[w for w in axis if w["family"]==groups[r] and w["split"]==split and
                          w["model"]==model and w["scope"]==mode]
                    assert len(rows)==6
                    old=np.array([[float(w["angle_mrad"])*.001,float(w["current_A"])]for w in rows])
                    np.testing.assert_allclose(old,per_axis[a],atol=1.e-11,rtol=0.)
                    output.append(dict(split=split,family=groups[r],model=model,scope=mode,
                         n=int(mask.sum()),axes=6,seeds=len(keys),rms_mrad=per_record[a,0]*1000.,
                         rms_A=per_record[a,1],mean_axis_mrad=per_axis[a,:,0].mean()*1000.,
                         mean_axis_A=per_axis[a,:,1].mean(),worst_angle_mrad=per_axis[a,:,0].max()*1000.,
                         worst_current_A=per_axis[a,:,1].max()))
    assert len(output)==192
    emit("coupling_records",output)
    for key in ("coupling","coupling_models"):
        emit(key,table(key))
    print("aligned",len(output))


if __name__=="__main__":
    run()
