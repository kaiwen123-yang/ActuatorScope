"""Guard the two new development roots by explicit signatures. No external test data."""
from common import *
import b2_data as data,b2_plant as b,b2_read as rd
import sys
from concurrent.futures import ProcessPoolExecutor
LOCK=b.HOME/"ABC2F.json"
TAGS=("test","repeat")
CODES=("plant","data","inverse","features","tangent","cuda","points","pointscore","align","limit","conditional",
       "response","read","readout","decisions","accept","stable","refresh","precision","confirm","lock","online",
       "sample","screen","model")
def manifest():
    files=[Path(__file__).with_name("b2_"+k+".py") for k in CODES]+[
        Path(__file__).with_name(k)for k in ("abc_score.py","abc_plant.py","common.py","coupled.py","b2_blind.sh")]
    return dict(folds={k:list(b.SPLITS[k]) for k in TAGS},
                plan=sha(TOP/"experiments/r36/b2_confirmation.md"),
                code={f.name:sha(f) for f in files},
                models={rd.path(m,s).name:sha(rd.path(m,s))for m in rd.MODES for s in data.SEEDS})
def valid():
    verify();check(json.loads(LOCK.read_text())==manifest(),"lock mismatch")
    print("signatures",sha(LOCK),flush=True)
def register():
    verify()
    check(not LOCK.exists(),"already frozen")
    check(not any(f.exists() for k in TAGS for f in data.keys(k)),"already accessed")
    import torch
    torch.set_num_threads(1)
    for m in rd.MODES:
        for seed in data.SEEDS:rd.frozen(m,seed,"cpu")
    write(LOCK,manifest());valid()
def generate(tag):
    check(tag in TAGS,"only simulated development folds")
    valid();b.function()
    data.data_path(tag,0).parent.mkdir(exist_ok=True,parents=True)
    tasks=[(tag,j) for j in range(0,b.SPLITS[tag][1],32)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        for k,_ in enumerate(pool.map(data.block,tasks)):
            if k%8==0:print("generated",k+1,tag,flush=True)
    valid()
if __name__=="__main__":
    if sys.argv[1:]==["freeze"]:register()
    elif len(sys.argv)==3 and sys.argv[1]=="generate":generate(sys.argv[2])
    else:valid()
