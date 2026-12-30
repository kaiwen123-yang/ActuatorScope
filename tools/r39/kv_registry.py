"""Verify KV aggregates and frozen receipts. Public mode needs the standard library only."""
from dx_registry import (require,load,table,tabular,validate_files,rollup,digest,TOP,SRC,REPORT)
from pathlib import Path
from urllib.parse import unquote
from collections import defaultdict
import re,sys,json,hashlib
INDEX=REPORT/"kv_public_index.csv"
STAGES=REPORT/"kv_stages.csv"
TOTALS=REPORT/"kv_totals.json"
REPLACED={"kvcauses":"kvcounter","kvpaired":"kvcounter","kvpairfix":"kvcounter","kvmatch":"kvmatched"}
PARTIAL={"kvcauses":72,"kvpaired":71,"kvpairfix":1,"kvmatch":144}
def public_files():
    return sorted(p for p in REPORT.glob("kv_*")if p.suffix in (".json",".csv",".svg")
                  and p not in (INDEX,STAGES,TOTALS))+sorted([p for p in SRC.glob("*kv*.py")
                    if p.name.startswith(("kv_","mx_kv"))]+[SRC/"mx_flow.py",SRC/"mx_tmux.sh",SRC/"dx_after.py",SRC/"dx_registry.py",SRC/"jx_figure.py"])

def stamp(a):
    return hashlib.sha256(json.dumps(sorted(a),ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
def record(root,preview):
    from mx_flow import verify
    matching=defaultdict(list);stages=[];stored={}
    for p in sorted(root.glob("kv*/manifest.json")):
        home=p.parent;tag=home.name
        require(re.fullmatch("kv[a-z0-9_]+",tag),tag)
        state=load(home/"state.json")
        if preview and state["state"]=="active":continue
        done=state["state"]=="complete"
        issue=tag in REPLACED
        require(done or issue and state["state"]=="failed",tag)
        require(done!=issue and not state["running"]and not state["waiting"],tag)
        exits=list(root.glob(tag+".wrapper.??????.exit"))
        codes=sorted(int(e.read_text())for e in exits)
        require(codes==[int(issue)],(tag,codes))
        if issue:
            require(state["failed"]==(["add5"]if tag=="kvpaired"else["summary"]),(tag,state["failed"]))
            require(load(root/REPLACED[tag]/"state.json")["state"]=="complete",tag)
        require(len(list(root.glob(tag+".wrapper.??????")))==len(codes),tag)
        data=load(p);sources=[];deps=set();entries=[];jobs=0;times=[];ends=[]
        for path,sha in data["inputs"].items():
            file=Path(path)
            if file not in stored:stored[file]=digest(file)
            require(stored[file]==sha,(tag,file.name))
            if file.is_relative_to(TOP):sources.append([file.relative_to(TOP).as_posix(),sha])
            if file.is_relative_to(root):
                name=file.relative_to(root).parts[0]
                if name!=tag and re.fullmatch("(?:dx|jx|kv)[a-z0-9_]+",name):deps.add(name)
        for action,task in data["spec"].items():
            folder=home/action
            if not (folder/"done.json").exists():
                require(issue and action in state["failed"]+state["blocked"],(tag,action));continue
            sig=load(folder/"done.json");verify(folder)
            require(sig["deps"]=={k:digest(home/k/"done.json")for k in task["deps"]},(tag,action,"inputs"))
            require(Path(sig["command"][2]).name==task["script"]and sig["command"][3:]==list(map(str,task["args"])),(tag,action))
            times.append(sig["started"]);ends.append(sig["ended"]);jobs+=1
            for key,(n,sha)in sig["files"].items():
                entries.append([action,key,n,sha])
                if done and key.endswith((".csv",".json")):matching[sha].append(f"{tag}/{action}/{key}")
        require(len(data["spec"])==state["total"]==jobs+len(state["failed"])+len(state["blocked"]),tag)
        require(jobs==state["done"]and (done or jobs==PARTIAL[tag]),tag)
        stages.append(dict(stage=tag,state=state["state"],wrapper=int(issue),cli_rejected=len(codes)-1,planned=state["total"],
            signed=jobs,failed=len(state["failed"]),blocked=len(state["blocked"]),replacement=REPLACED.get(tag,""),
            outputs=len(entries),bytes=sum(v[2]for v in entries),first=min(times,default=""),last=max(ends,default=""),
            input_stages=" ".join(sorted(deps)),code_sha256=stamp(sources),files_sha256=stamp(entries)))
    idx=[]
    for p in public_files():
        sha=digest(p);kind="program"if p.parent==SRC else"figure"if p.suffix==".svg"else"aggregate"
        src=""if kind=="program"else"tools/r39/kv_figure.py"if kind=="figure"else"|".join(sorted(matching[sha]))
        require(src or kind=="program",p.name)
        idx.append(dict(file=p.relative_to(TOP).as_posix(),kind=kind,origin=src,bytes=p.stat().st_size,sha256=sha))
    return stages,idx

def count(stages,idx):
    return dict(**rollup(stages),cli_rejected=sum(int(r["cli_rejected"])for r in stages),index_rows=len(idx),
       **{k:sum(r["kind"]==k for r in idx)for k in ("program","aggregate","figure")})
def private(mode):
    from mx_flow import DIR
    stages,idx=record(DIR,mode=="--preview");s=count(stages,idx)
    print(json.dumps(s))
    if mode=="--preview":return
    require(s["failures"]==REPLACED and s["completed"]==15,"incomplete inventory")
    data={INDEX:tabular(idx),STAGES:tabular(stages),TOTALS:json.dumps(s,sort_keys=True,indent=2)+"\n"}
    if mode=="--freeze":
        require(not any(p.exists()for p in data),"catalog exists")
        for p,t in data.items():p.write_bytes(t.encode())
    else:
        for p,t in data.items():require(p.read_bytes()==t.encode(),p.name)

def checks():
    def read(k):return load(REPORT/("kv_"+k+".json"))
    def csv(k):return table(REPORT/("kv_"+k+".csv"))
    for k in ("live","fast","guard"):
        q=read(k+"_result")
        require(q["n"]==72 and q["packets"]==q["n"]*64 and q["max_gap"]<1.e-7,k)
        require(0<=q["applied"]<=q["accepted"]<=72 and q["on_time"]<=72,k)
        timing={r["section"]:r for r in csv(k+"_times")}
        require(int(timing["elapsed"]["over50"])==q["late"],k)
        for row in csv(k+"_results"):
            require(0<=int(row["large"])<=int(row["timely_joint"])<=int(row["joint"])<=int(row["task"])<=int(row["kinematic"])<=int(row["force"])<=72,row)
            require(int(row["joint"])+int(row["burden"])<=72,row)
    for k in ("roll","peak","est"):
        v=read(k+"_result");rows=csv(k+"_pairs")
        require(len(rows)==v["tests"]and v["n"]==72,k)
        for row in rows:
            require(float(row["lo"])<=float(row["delta"])<=float(row["hi"]),row)
    world=read("world_result")["groups"]
    for k,g in world.items():
        require(g["episodes"]==8*g["n"]and sum(g["family"])==g["n"] and g["ten_ms"]==320*g["episodes"],k)
    for k in ("omx","local","blend"):
        rows=csv(k+"_results"if k=="blend"else k+"_summary");detail=csv(k+"_detail")
        key="group"if k=="blend"else"panel"
        for row in rows:
            raw=[v for v in detail if v["method"]==row["method"]and v[key]==row[key]]
            require(len(raw)==len(set(v["direction"]for v in raw))==6,k)
            for f in ("vector_rmse_N","magnitude_rmse_N"):
                require(abs(float(row[f])-sum(float(v[f])for v in raw)/6)<1.e-8,(k,row["method"]))
    for r in csv("counter_menu"):
        require(int(r["conditions"])==144 and int(r["feasible"])==int(r["selected"])+int(r["miss"]),r)
        require((r["menu"]=="zero")==r["rule"].startswith("no_"),r)
    for r in csv("repeat_repeat"):
        require(int(r["both_all_seeds"])<=min(int(r["both_in_one_seed"]),int(r["all_seeds_one_future"]))<=int(r["any"])<=int(r["n"]),r)
    for r in csv("diagnose_drop"):
        require(int(r["task"])==sum(int(r[n])for n in ("rms_only","peak_only","both","neither")),r)
    for r in csv("diagnose_signs"):
        require(int(r["correct"])<=int(r["nonzero"])<=int(r["entries"])and int(r["missed_increases"])<=int(r["increases"]),r)
    return sum(g["episodes"]for g in world.values())
def public():
    stages=table(STAGES);idx=table(INDEX);totals=load(TOTALS);files=public_files()
    require(count(stages,idx)==totals and totals["failures"]==REPLACED,"rollup")
    complete={r["stage"]for r in stages if r["state"]=="complete"}
    require(len(complete)==15 and len(files)==len(idx),"coverage")
    for r in stages:
        require(int(r["planned"])==sum(int(r[k])for k in ("signed","failed","blocked")),r["stage"])
        require((r["stage"]in complete and r["wrapper"]=="0")or(r["replacement"]in complete and r["wrapper"]=="1"),r["stage"])
    for p,r in zip(files,idx):
        require(TOP/r["file"]==p and digest(p)==r["sha256"]and int(r["bytes"])==p.stat().st_size,p.name)
        if r["kind"]=="aggregate":require(all(h.split("/")[0]in complete for h in r["origin"].split("|")),p.name)
        if r["kind"]=="figure":require(TOP/r["origin"]==SRC/"kv_figure.py" and (TOP/r["origin"]).is_file(),p.name)
    rows=validate_files(files+[INDEX,TOTALS,STAGES]);links=0
    for doc in REPORT.glob("kv_*.md"):
        for value in re.findall(r"\]\(([^)\s]+)\)",doc.read_text(encoding="utf8")):
            if value.startswith(("http:","https:","#")):continue
            dst=(doc.parent/unquote(value.split("#")[0])).resolve()
            require(dst.is_relative_to(TOP)and dst.exists(),(doc.name,value));links+=1
    print(json.dumps(dict(**totals,csv_rows=rows,local_links=links,world_episodes=checks())))
if __name__=="__main__":
    if len(sys.argv)>1:
        require(sys.argv[1:]in (["--private"],["--freeze"],["--preview"]),"mode")
        private(sys.argv[1])
        if sys.argv[1]=="--preview":sys.exit()
    public()
