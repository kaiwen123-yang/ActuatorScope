"""Second software clock. No change to candidate budget or timing rules."""
import mx_utclock as old
from uw_parallel import make,episode,bound
from mx_flow import TOP,Task,DIR
from pathlib import Path
import os
def plan():
    f=old.plan()["clock"].files+("uw_parallel.py","mx_uwclock.py",DIR/"utclock/clock/done.json")
    return {"clock":Task("mx_uwclock.py",files=f,cpu=12)}
run=bound(old.run,make=make,episode=episode)
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
