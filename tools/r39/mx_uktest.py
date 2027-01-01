"""Compare equal acceptance on the completed held-out set. Never train on an unseen driver."""
from mx_ukfit import *
from mx_ucgrade import grade
ALL=(*TRAIN,"complete")
def plan():
    f=KFILES+("mx_uktest.py","mx_ucgrade.py",*receipts(),DIR/"ukfit/summary/done.json",
          *(DIR/"ukfit"/key("complete",s)/"done.json"for s in SEEDS),*sorted(files([j for j in range(144)if j%4>=2])))
    return {"summary":Task("mx_uktest.py",files=f)}
if __name__=="__main__":
    bound(grade,get=mixed,TRAIN=ALL,bank=trained)(Path(os.environ["MX_OUT"]))
