"""R39D frozen choices. One graph for all models, no labels in this process."""
from base39 import *
from jobs39 import job, run
from choices39 import P, METHODS, files

if __name__ == "__main__":
    jobs=[job(m,["choices39.py",m],files(m),pool="gpu")for m in METHODS]
    jobs.append(job("lock",["choices39.py","lock"],[P/"locked.json"],deps=METHODS))
    run("bank",jobs,dict(cpu=1,gpu=6),check="--check" in sys.argv)
