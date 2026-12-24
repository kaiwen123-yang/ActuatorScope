"""Offline reproduction of the two missing E26 summaries without rewriting original exports."""
import os
from pathlib import Path
import sys
import subprocess

from base37 import RUN, TOP, LEGACY, D, sha, get, write


def main():
    sys.path.insert(1, str(LEGACY.parent))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable,'-B',str(LEGACY/'check26.py'),'--receipts'],env=env,check=True)
    import common
    import retained26
    import world26
    output=D/'tmp'/'e26verify'
    output.mkdir(exist_ok=True)
    common.OUT=output
    retained26.VERSION=retained26.sig()
    retained26.score()
    world26.verify_examples()
    results={}
    for name in ('e26api.json','e26k.json'):
        a=sha(output/name)
        b=sha(TOP/'experiments/r36'/name)
        assert a==b,(name,a,b)
        results[name]=a
    write(D/'results'/'historical26.json',dict(public=results,tests=8,hardware=False))


if __name__=='__main__':
    main()
