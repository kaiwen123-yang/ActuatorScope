"""Separate causal checks on 32 development histories, including unseen suffix attacks."""
import argparse
from pathlib import Path

import numpy as np

from p14_cause import data,SelectedPlant
from p14_cause_api import library,generate,intervene,disturbance
from p13_runtime import Observer,Engine


def check(out):
    engine=Engine(out/"test_build")
    lib=library(out/"build")
    raw=data(4)
    committed=raw["committed"]
    archive=np.load(out/"common/part_0000.npz",allow_pickle=False)
    q=archive["cost"]
    observed=archive["policy"].reshape(32,12,7,12)
    acted=archive["executed"].reshape(32,12,7,12)
    archive.close()
    # Regenerate GN's own prefix, without using any archived decisions.
    independent=generate(lib,raw,committed,workers=1,ticks=(0,4,11),noise_root=111216)
    np.testing.assert_array_equal(independent["q"],q[:,(0,4,11)])
    source,noise=disturbance(raw,111216)
    ids=np.arange(32)
    at=(np.arange(32)*7+3)%11
    choice=(ids+independent["gn_pair"][ids,at]//7+1)%7
    forced=np.full((32,1,12),-1,np.int8)
    forced[ids,0,at]=choice
    original=intervene(lib,raw,committed,forced,source,noise,workers=1)
    np.testing.assert_array_equal(original["policy"][:,0],observed[ids,at,choice])
    np.testing.assert_array_equal(original["action"][:,0],acted[ids,at,choice])
    # Measurements with source index >= the intervention instant can be
    # arbitrarily different. The current decision and old trajectory must
    # not change. Also vary all scheduled overrides strictly in the future.
    shocked=noise.copy()
    altered=forced.copy()
    for i,t in enumerate(at):
        shocked[i,17*t:]+=100.
        altered[i,0,t+1:]=(i+np.arange(t+1,12))%7
    future=intervene(lib,raw,committed,altered,source,shocked,workers=1)
    later_changes=0
    for i,t in enumerate(at):
        np.testing.assert_array_equal(future["policy"][i,0,:t+1],original["policy"][i,0,:t+1])
        np.testing.assert_array_equal(future["y"][i,0,:17*(t+1)],original["y"][i,0,:17*(t+1)])
        later_changes+=int(np.any(future["y"][i,0]!=original["y"][i,0]))
    assert later_changes>0
    # Independent public Python state machine, including full derivatives
    # disabled by the faster native GN evaluator.
    for i in range(32):
        system=SelectedPlant(raw,i)
        rx=raw["rx"][i]
        last=0
        rows=[]
        with Observer(engine,rx[:200],raw["plan"][i],raw["gain"][i],
                      raw["ref"][i],committed[i],cut=200) as model:
            packets=rx[200:]
            for k in range(12):
                model.prepare(17*k,last)
                model.update(packets)
                assert int(model.indices[1])==int(original["policy"][i,0,k])
                last=int(choice[i] if k==at[i] else model.indices[1]//7)
                packets,y=system.step(last)
                rows.append(y)
        np.testing.assert_array_equal(np.concatenate(rows),original["y"][i,0])
    print("PASS 672 independently recomputed Q values, 384 full observer decisions,",
          "32 suffix replacements, trajectories changed downstream",later_changes)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    check(cli.parse_args().out)
