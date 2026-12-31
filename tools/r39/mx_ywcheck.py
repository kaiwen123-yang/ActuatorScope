"""Run each drive once before scheduling 288 geometry reconstructions."""
from mx_ywposture import *
def plan():
    return {"check":Task("mx_ywcheck.py",files=FILES+("mx_ywcheck.py",)+tuple(DIR/"ylexec"/tag(r,i)/"done.json"for r,i in POP[:4]))}
if __name__=="__main__":
    x=[case(r,i)for r,i in POP[:4]]
    result(dict(n=4,maximum=np.stack([t[-1]for t in x]).max(0).tolist()))
