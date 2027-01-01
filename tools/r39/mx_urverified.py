"""Enforce the frozen prefix exactly for the supplementary reversed movement. Re-run the entire set."""
from mx_urall import *
from mx_yadirect import bound
import dataclasses
def exact(g,W,past,old,ledger,anchor):
    menu,status=candidates2(g,W,past,old,ledger,anchor)
    for name,z,_ in menu:
        if not np.array_equal(old[:5],z[:5]):
            assert name=="reverse" and abs(z[:5]-old[:5]).max()<1.e-14
            z[:5]=old[:5]
        np.testing.assert_array_equal(old[:5],z[:5])
    return menu,status
def plan():
    from mx_urall import plan as prior
    return {k:dataclasses.replace(v,script="mx_urverified.py",files=(*v.files,"mx_urall.py","mx_yadirect.py"))for k,v in prior().items()}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:]);x,c=bound(cases,candidates2=exact)(r,i)
        with np.load(verify(DIR/"ueplan"/tag(r,i))/"plan.npz")as f:
            z=f["moves"][:,0,:5];level=abs(np.clip(z,-.00052,.00052)-z).max((1,2))
            assert not ((level>0)&(f["role"]==5).any(1)).any()
        np.savez(out/"all.npz",**x);result(dict(c,prefix_rounded=int((level>0).sum()),value=float(level.max())))
