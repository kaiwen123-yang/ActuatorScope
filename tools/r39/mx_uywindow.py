"""Bind the worker explicitly. The graph factory and the planning callable have different signatures."""
import mx_uyclock as original
import mx_utclock as clock
import ut_worker
import dataclasses,os
from mx_yadirect import bound
from pathlib import Path
from uj_core import T
from mx_utclock import POP,read
def plan():
    q=original.plan()["clock"]
    return {"clock":dataclasses.replace(q,script="mx_uywindow.py",files=q.files+("mx_uywindow.py",))}
if __name__=="__main__":
    assert not T[:15*6,18:].any()and T[15*6:16*6,18:].any()
    for r,i in POP:
        d=read(r,i)
        assert not d["joint_M"][:,:15,:,18:].any()
    trial=bound(original.episode,plan=ut_worker.plan)
    bound(clock.run,episode=trial)(Path(os.environ["MX_OUT"]))
