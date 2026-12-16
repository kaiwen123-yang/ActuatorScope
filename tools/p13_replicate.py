"""Locked additional development panels, 13121693 calibration then 13121692 evaluation."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import p13_menu_views as mv

PARTS={"cal":(13121693,128,0),**{f"repeat{i}":(13121692,256,i*256) for i in range(4)}}
WORK=mv.OUT/"replicate"


@contextmanager
def partition(key):
    root,size,off=PARTS[key]
    original_pack,original_tag=mv.pack,mv.tag
    def local_pack(first,n,split):
        assert split==key and first+n<=size
        return original_pack(first+off,n,"all")
    def local_tag(split):
        assert split==key
        return dict(original_tag(key),offset=off,size=size,partition=mv.fam.digest(Path(__file__)))
    with patch.multiple(mv,SPLITS={key:(root,size),"all":(root,1024)},OUT=WORK,
                        pack=local_pack,tag=local_tag):
        yield


def blocks(calibration):
    for key in (["cal"] if calibration else [f"repeat{i}" for i in range(4)]):
        with partition(key):
            yield from mv.read_menu(key)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("part",choices=list(PARTS))
    args=cli.parse_args()
    with partition(args.part):
        mv.collect(args.part,True)
        mv.collect(args.part,False)
