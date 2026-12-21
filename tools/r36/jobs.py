"""Finite offline queue: paired clean/K processes, append-only receipts, resumable arm-level work."""
import concurrent.futures as cf
import subprocess,sys,os,fcntl,time,json
from common import *
def trial(job):
    kind,seed=job
    failures=[]
    for lane,arms in [("clean","T5,T5-X,T7-K,T4,T1,T1-F"),("withK","T6,T7,T2,T3")]:
        name=f"{kind}-{seed}-{lane}"
        log=RUN/"logs"/(name+".log")
        while True:
            try:
                free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).splitlines()[0])
                if free>26000:break
            except (ValueError,subprocess.SubprocessError):pass
            time.sleep(30)
        print("START",name,flush=True)
        with log.open('a') as out:
            rc=subprocess.call([sys.executable,"-Bu","tools/r36/pilot.py",kind,str(seed),arms],stdout=out,stderr=subprocess.STDOUT,cwd=TOP)
        write(RUN/"state"/(name+".json"),dict(rc=rc,code=sha(TOP/"tools/r36/pilot.py"),log_sha=sha(log)))
        print("FINISH",name,rc,flush=True)
        if rc:failures.append(name)
    return failures

def main():
    verify()
    with (RUN/"state/train.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("H","K","P","S"):
            check(sha(OUT/(name+".json"))==sha(TOP/("experiments/r36/"+name+".json")),"input report")
        jobs=[(m,s) for s in SEEDS for m in ("plain","signed")]
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            failed=sum(ex.map(trial,jobs),[])
        write(RUN/"state/train.done",dict(failed=failed,expected=240))
        check(not failed,str(failed))
if __name__=="__main__":main()
