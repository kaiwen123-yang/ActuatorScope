"""Regenerate disposable P1S training intermediates from retained raw inputs and original fits.

No data are removed by this script. A disposable comparison directory is automatically
released. For an explicit restore only missing outputs are installed, without replacement.
"""
from pathlib import Path
import fcntl
import os
import sys
import tempfile
import torch as t

from base37 import D, TOP, sha, get, write
import p1s_world as bank
import p1s_ident as features


def regenerate(tag,restore=False):
    assert tag in bank.d.TRAIN
    normal=bank.path
    world=normal(tag)
    packed=features.path(tag)
    meta=get(packed.with_suffix('.json'))
    stamp=get(bank.D/'state'/'world.json')
    assert meta['sha']==sha(packed)==get(bank.D/'state'/'packed.json')['hashes'][tag]
    assert meta['world']==stamp['files'][tag]
    with tempfile.TemporaryDirectory(dir=D/'tmp',prefix='verify_') as tmp:
        file=Path(tmp)/(tag+'.npz')
        try:
            bank.path=lambda k: Path(tmp)/(k+'.npz')
            bank.one(tag)
        finally:
            bank.path=normal
        obj=get(file.with_suffix('.json'))
        assert obj['sha']==sha(file)==meta['world']
        assert obj['raw']==sha(bank.d.path(tag))
        archived=world.with_suffix('.json')
        if world.exists():
            assert world.is_file() and not world.is_symlink() and sha(world)==obj['sha']
        if archived.exists():
            assert archived.is_file() and not archived.is_symlink()
            assert sha(archived)==sha(file.with_suffix('.json'))
        if restore:
            for src,dst in [(file,world),(file.with_suffix('.json'),archived)]:
                if not dst.exists():
                    os.link(src,dst)
        return dict(tag=tag,world=obj['sha'],sidecar=sha(file.with_suffix('.json')),
                    fits=obj['fits'],raw=obj['raw'],pack=meta['sha'],size=file.stat().st_size,
                    sidecar_size=file.with_suffix('.json').stat().st_size)


def check_retained():
    for tag in bank.d.TRAIN:
        # Read actual training contents through the original loader, not just names.
        arrays=features.load(tag,supervised=True)
        assert len(arrays)==7 and all(len(x)==4096 for x in arrays)
    for tag in ['pilot','valid','cal','check',*bank.d.TEST]:
        assert sha(bank.path(tag))==get(bank.path(tag).with_suffix('.json'))['sha']
    return True


def main(mode):
    t.set_num_threads(1)
    bank.co.verify()
    with (bank.D/'state'/'world.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='retained':
            check_retained()
            print('Verified all 24 P1S training packs and retained non-training banks')
            return
        if mode not in ('verify','pilot','restore'):
            raise ValueError(mode)
        tags=bank.d.TRAIN[:1] if mode=='pilot' else bank.d.TRAIN
        rows=[]
        for tag in tags:
            if mode=='restore' and bank.path(tag).is_file() and bank.path(tag).with_suffix('.json').is_file():
                assert sha(bank.path(tag))==get(bank.path(tag).with_suffix('.json'))['sha']
                continue
            rows.append(regenerate(tag,mode=='restore'))
        if mode=='verify':
            assert check_retained()
            write(D/'results'/'regeneration.json',dict(blocks=rows,retained=True,
                 bytes=sum(r['size']+r['sidecar_size']for r in rows),
                 recipe=sha(bank.__file__),recovery=sha(__file__)))
        print('completed',mode,len(rows))


if __name__=='__main__':
    main(sys.argv[1])
