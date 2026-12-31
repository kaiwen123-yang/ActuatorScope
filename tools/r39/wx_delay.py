"""Move the first permitted reference correction from u18 to u22.
Zero full rows in reduced-coordinate space BEFORE optimization, never crop an already computed action."""
from types import FunctionType
from wg_paths import basis,projection,aim as full_aim,plan as full_plan
import numpy as np,wm_joint
CUT=7
def bind(f,**kw):
    assert f.__closure__ is None and set(kw)<=f.__globals__.keys()
    return FunctionType(f.__code__,dict(f.__globals__,**kw),argdefs=f.__defaults__)
def wait_for_wire(a,d,nominal,pose=1.,span="full"):
    R=projection(a,d,nominal,pose,span)
    mask=np.any(basis()[:CUT]!=0.,axis=0)
    assert not np.any(basis()[CUT-1,~mask])and np.any(basis()[CUT,~mask])
    if span=="late":assert not R[np.repeat(mask,6)].any()
    R[np.repeat(mask,6)]=0.
    return R
aim=bind(full_aim,projection=wait_for_wire)
plan=bind(full_plan,aim=aim)
decisions=bind(wm_joint.decisions,plan=plan)
first_choice=bind(wm_joint.first_choice,decisions=decisions)
make=bind(wm_joint.make,first_choice=first_choice)
