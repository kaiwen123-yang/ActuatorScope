"""Explicitly index the policy axis for the five-dimensional controller array."""
import mx_yuvariance as old
from mx_yuvariance import os,Path,joint_contact,np,Task
from mx_yadirect import bound
def stages(x):
    assert x.shape==(720,3,4,5,40)
    y=x[:,:,:,1:,:];b=x[:,:,:,:1,:];d=y-b
    z=joint_contact(y,b)
    fields=dict(force=z["force"],position=z["kinematic"],task=z["task"],
         rms=z["task"]&(d[...,16:28]<=1.e-7).all(-1),peaks=z["task"]&(d[...,28:40]<=1.e-7).all(-1),
         full=z["joint"],low=~z["over5"])
    assert all(v.shape==(720,3,4,4)for v in fields.values())
    return fields
def plan():
    return {"summary":Task("mx_yufactors.py",files=old.plan()["summary"].files+("mx_yadirect.py","mx_yuvariance.py"))}
if __name__=="__main__":bound(old.report,stage_values=stages)(Path(os.environ["MX_OUT"]))
