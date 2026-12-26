"""Submit the predeclared transfer evaluation after an actual tmux training result."""
import argparse
from pathlib import Path
import subprocess as sp
import sys
import time
from core38 import D, SRC, sha, read, write


def wait_stage(stage):
    assert stage.replace("_","").isalnum()
    code = D/"state"/(stage+".rc")
    while not code.exists():
        if sp.run(["tmux","has-session","-t","=as-r38-"+stage],capture_output=True).returncode:
            if not code.exists():
                raise RuntimeError("No session or exit record: "+stage)
            break
        time.sleep(25)
    assert int(code.read_text())==0,stage


def run(*args):
    sp.run([sys.executable,"-Bu",str(SRC/args[0]),*args[1:]],check=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("training_session")
    args = parser.parse_args()
    wait_stage(args.training_session)
    run("queue38.py","verify","training")
    place = D/"records/transfer"
    assert sha(SRC/"transfer38.py")==read(place/"old.json")["source"]["tools/r38/transfer38.py"]
    run("transfer38.py","new")
    run("transfer38.py","report")
    write(place/"done.json",dict(old=sha(place/"old.json"),new=sha(place/"new.json"),
          report=sha(place.parent/"frozen_ak.csv")))
