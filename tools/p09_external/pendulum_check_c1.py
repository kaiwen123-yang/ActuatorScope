"""Apply two previously fixed 6-file fits and a support test to C.1.
Run python pendulum_check_c1.py /path/to/double_pendulum
"""
from pathlib import Path
import sys
import pendulum_check as pc
import pendulum_support as ps
c1={
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-142917/trajectory.csv": "bebfa4002c5f75bf8d4612718e66f4178bee0646",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-143339/trajectory.csv": "c73c4827a94dc572746ac6ea1c49add0e24ee4a8",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-143524/trajectory.csv": "0303ff2b081ab0c407e7464afcad29579d884a4e",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-143601/trajectory.csv": "7155457ed3674907cea7c1ccd8ee84090f275e0f",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-143704/trajectory.csv": "c14ca60ef24ee53ebd0f898a2cd1f0afa63b4f75",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-143747/trajectory.csv": "9c0a4dff718855f30f40c5009065382e0593cd1a",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-143906/trajectory.csv": "55ec2fcd726f55b1ef1139742610c8a78655bc39",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-144003/trajectory.csv": "f9bd41255ca1ad61961d2a888693194f58469897",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-144115/trajectory.csv": "ff6c10e76fa450128ff9252288c135301f16a339",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-144419/trajectory.csv": "9f0390e9fe3a2b75f05e9065a6cbc644bfaece3e",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-144520/trajectory.csv": "fd950bdbbbf9dbb5b77c2fbcf98ac1fb1b6d2a07",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-144700/trajectory.csv": "498e8e019685010e51719015312fba1cb123dbea",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-144758/trajectory.csv": "e2c1f35805941e50b43256642f2b3e1a5c47105d",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-154220/trajectory.csv": "0aaa423d5f7a53db6c9bfedfe37ee34bb88be2d1",
  "data/experiment_records/design_C.1/sys_id/20230629/20230629-154548/trajectory.csv": "eea95ba9f018f0c7e240db85d4ab754d703023a2"
}
def compare(path):
    pc.additional=c1
    records=pc.read(path,True)
    features={k:pc.features(z) for k,z in records.items()}
    for split in ['design_A.0','design_C.0']:
        tr={k:v for k,v in features.items() if k.startswith(split)}
        ts={k:v for k,v in features.items() if k.startswith('design_C.1')}
        print('train',split)
        print(pc.models)
        pc.score(tr,ts)
    ps.main(path,third=True)
if __name__=='__main__': compare(Path(sys.argv[1]))
