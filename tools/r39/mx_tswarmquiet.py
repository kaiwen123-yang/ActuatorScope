"""Reference host integration with cached update and no other active ActuatorScope simulation workers."""
from mx_tsrapid import F,Task,DIR,Path,measure,os
def plan():
    return {"summary":Task("mx_tswarmquiet.py",("quiet-one",),files=F+("mx_tsrapid.py","mx_tsquiet.py",
           DIR/"tsrapid/summary/done.json",DIR/"tsquiet/summary/done.json"),cpu=3)}
if __name__=="__main__":measure(Path(os.environ["MX_OUT"]),"quiet-one")
