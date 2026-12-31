"""Independent arithmetic checks on published Y tables. Only Python's standard library is needed."""
from collections import Counter,defaultdict
import math,csv,json,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]/"experiments/r39"
def table(name):
    with (ROOT/(name+".csv")).open(encoding="utf8",newline="")as f:return list(csv.DictReader(f))
def scalar(name):
    return json.loads((ROOT/(name+".json")).read_text(encoding="utf8"))
def same(a,b,eps=1.e-10):
    assert math.isclose(float(a),float(b),rel_tol=eps,abs_tol=eps),(a,b)
def pick(rows,**kw):
    a=[q for q in rows if all(q[k]==str(v)for k,v in kw.items())]
    assert len(a)==1,(kw,len(a))
    return a[0]
def fit():
    records=[("yb_fit_training",33,2600),("yd_fit_training",33,2400),("yf_fit_history",30,1800),
             ("yj_fit_fit",33,2400),("yn_fit_training",33,1950)]
    for f,n,k in records:
        v=table(f)
        assert len(v)==n and all(int(a["n"])==432 and int(a["steps"])==k for a in v)
        assert len({(a["kind"],a["seed"])for a in v})==n
        assert set(Counter(a["kind"]for a in v).values())=={3}
    assert sum(n*k for f,n,k in records)==362550
def algebra():
    x=scalar("ya_wire_result")
    assert x["holds"]==600*2*2 and x["interventions"]==x["holds"]*2*2*48 and x["maxgap"]<1.e-8
    for q in table("ya_diff_power"):
        same(q["all"],sum(float(q[c])for c in ("command","actuator","extra","cp","cr","pr")))
    err={(v["split"],v["group"],v["method"]):v for v in table("ya_diff_errors")}
    for q in table("ya_risk_confusion"):
        tp,fp,tn,fn=map(float,[q[k]for k in ("tp","fp","tn","fn")])
        same(tp+fp+tn+fn,1.);same(tp+fn,q["inc"]);same(tp+fp,q["claim"]);same(fp+fn,q["error"])
        if q["risk_if_clear"]:same(fn/(tn+fn),q["risk_if_clear"])
        if float(q["eps"])==1.e-7 and q["bundle"]=="all":
            same(err[q["split"],q["group"],q["method"]]["joint"],q["error"])
    assert scalar("yj_mask_result")["gap"]==0.
    assert scalar("yn_basis_result")["gap"]<1.e-10
    for s in ("cal","dev"):
        for q in table("yb_"+s+"_risk"):
            same(q["joint"],float(q["missed"])+float(q["alarm"]))
            if q["risk_if_free"]:same(q["risk_if_free"],float(q["missed"])/float(q["free"]))
    for r in table("yg_same_ceiling"):
        a,b,c,n=map(int,[r[k]for k in ("same_rule","per_history","per_future","n")]);assert 0<=a<=b<=c<=n
def exact(m,n):
    k=m+n
    return min(1.,sum(math.comb(k,i)for i in range(min(m,n)+1))*2/(2**k))
CONFIGS=(
  ("yc_main","all_control","passed","all_pairs",(441,),65),("yh_run","test_control","success","test_pairs",(443,),35),
  ("yk_actual","scores","success","pairs",(445,),26),("yl_new","scores","success","contrasts",(446,447),24),
  ("yo_test","scores","success","pairs",(448,),24),("yq_test","scores","success","pairs",(451,452),18))
def include(g,roots):
    ids={(b*10000+h,i)for b in roots for h in (31,32)for i in range(72)}
    if g=="all":return ids
    if g=="new_family":return {x for x in ids if x[1]%4>=2}
    if g=="fit_family":return {x for x in ids if x[1]%4<2}
    if g in ("memory","rate","play","reversal"):
        j=("memory","rate","play","reversal").index(g);return {x for x in ids if x[1]%4==j}
    if g.startswith(("novel_batch","batch")):
        return {x for x in ids if x[0]//10000==roots[int(g[-1])-1]and (not g.startswith("novel_")or x[1]%4>=2)}
    if g.isdigit():return {x for x in ids if x[0]==int(g)}
    raise ValueError(g)
def arms(partial):
    accepted={};all_rows={}
    for tag,name,proof,pairs,roots,size in CONFIGS:
        if partial and not (ROOT/(tag+"_"+name+".csv")).exists():continue
        score=table(tag+"_"+name);ok=defaultdict(set)
        keys={r["method"]for r in score};assert len(keys)==size
        system=include("all",roots)
        for v in table(tag+"_"+proof):
            k=v["method"];a=int(v["root"]),int(v["parent"])
            assert k in keys and a in system and a not in ok[k]
            ok[k].add(a)
            assert float(v.get("min_mN",v.get("min_slide_N")))>0.
        valid={}
        for v in score:
            g=v["group"];k=v["method"]
            if g not in valid:valid[g]=include(g,roots)
            assert int(v["n"])==len(valid[g]),(tag,g,v["n"],len(valid[g]))
            assert len(ok[k]&valid[g])==int(v["joint"]),(tag,k,g)
            assert 0<=int(v["large"])<=int(v["joint"])<=int(v["task"])<=int(v["n"])
            all_rows[tag,g,k]=v
        for r in table(tag+"_"+pairs):
            if r["metric"]!="joint":continue
            g=r.get("group","all");left=r["method"];right=r["reference"]
            if left=="BC_interaction":continue
            a=ok[left]&valid[g];b=ok[right]&valid[g]
            same((len(a)-len(b))/len(valid[g]),r["delta"])
            assert len(a-b)==int(r["higher"])and len(b-a)==int(r["lower"]),(tag,left,right)
            if r.get("p"):same(exact(len(a-b),len(b-a)),r["p"])
        if name=="scores":
            path=ROOT/(tag+"_severe.csv")
            risk=Counter(v["method"]for v in table(tag+"_severe"))if path.is_file()else Counter()
            for k in keys:assert risk[k]==int(all_rows[tag,"all",k]["over5"]),(tag,k)
        for k in keys:
            for r,i in ok[k]:accepted[r,i,k]=True
    formula=pick(table("yl_new_contrasts"),group="all",metric="joint",method="BC_interaction")
    z=[int(all_rows["yl_new","all",k]["joint"])for k in ("coarse","no_model","no_metric","both_off")]
    same(formula["delta"],(z[0]-z[1]-z[2]+z[3])/288.)
    for q in table("yh_risk_case"):
        same(q["difference_mNm"],float(q["new_mNm"])-float(q["old_mNm"]))
        same(q["percent"],100.*float(q["difference_mNm"])/float(q["old_mNm"]))
    return accepted
def axial():
    for tag,size in (("ye_all",2048),("yi_all",4096),("yp_test",4096)):
        a=scalar(tag+"_result");assert a["n"]==size
        assert a.get("measurements",a.get("logical"))==a["n"]*a["methods"]*32*8
    for q in table("ye_all_decisions"):
        assert int(q["moved"])<=int(q["total"])
        if int(q["packet"])==4:assert int(q["moved"])==0
    v=table("yp_test_control")
    for p,n in (("unseen",4096),("pooled",8192)):
        for group in ("primary","extra","interior","endpoints","shift"):
            sub=[q for q in v if q["panel"]==p and q["group"]==group]
            base=pick(sub,method="static")
            for q in sub:
                assert int(q["n"])==n and int(q["joint"])<=int(q["within"])<=n
                same(float(base["loss_mrad"])-float(q["loss_mrad"]),q["gain_mrad"])
    for b in ("physics","joint"):
        for g in ("channel","gate","old","coarse_nodes","replan"):
            for s,n in (("unseen",4),("pooled",8)):
                a=[r for r in table("yp_test_by_root")if r["posterior"]==b and r["term"]==g and(s=="pooled"or r["role"]=="new")]
                assert len(a)==n
                q=pick(table("yp_test_contrast"),panel=s,posterior=b,effect=g,group="primary")
                same(q["mrad"],sum(float(v["mrad"])for v in a)/n)
                assert sum(int(v["better"])for v in a)==int(q["improved"])
def pooled(accepted):
    rows=table("yt_full_parents")
    unique=set();groups=defaultdict(list)
    for v in rows:
        k=v["method"];panel=v["panel"];r,i=int(v["root"]),int(v["i"])
        assert (panel,r,i,k)not in unique
        assert int(v["joint"])==int(accepted.get((r,i,k),False))
        unique.add((panel,r,i,k))
        groups[panel,k].append(v)
    for v in table("yt_full_controls"):
        q=groups[v["panel"],v["method"]]
        if v["group"]=="all":subset=q
        elif v["group"].startswith("batch"):subset=[r for r in q if int(r["root"])//10000==int(v["group"][5:])]
        elif v["group"].isdigit():subset=[r for r in q if r["root"]==v["group"]]
        else:
            roots=tuple(sorted({int(r["root"])//10000 for r in q}))
            c=include(v["group"],roots)
            subset=[r for r in q if (int(r["root"]),int(r["i"]))in c]
        assert len(subset)==int(v["n"])
        for f in ("task","joint","large","over5"):
            assert sum(int(q[f])for q in subset)==int(v[f]),(v["panel"],v["method"],v["group"],f)
        same(1000.*float(v["slide_N"]),sum(float(v["slide_mN"])for v in subset)/len(subset))
    info=scalar("yt_full_result")
    assert (info["n"],info["primary"],info["module"])==(1008,720,576)
    for v in table("yt_full_comparisons"):
        if v["p"]:same(v["p"],exact(int(v["higher"]),int(v["lower"])))
    def pass_fraction(bits,mask):
        groups=defaultdict(list)
        for i,(a,b,c)in enumerate(itertools.product(range(3),range(2),range(2))):
            key=tuple(z for j,z in enumerate((a,b,c))if (mask>>j)&1==0)
            groups[key].append((bits>>i)&1)
        return sum(min(w)for w in groups.values())/len(groups)
    cache={}
    for r in table("yu_split_cells"):
        w=int(r["mask"])
        assert int(r["count"])==w.bit_count()
        assert int(w==4095)==int(accepted.get((int(r["root"]),int(r["parent"]),r["method"]),False))
        if w not in cache:
            q=[pass_fraction(w,m)for m in range(8)]
            cache[w]=[sum((q[m]-q[m|(1<<j)])/(3.*math.comb(2,m.bit_count()))for m in range(8)if not m&(1<<j))for j in range(3)]
        for f,d in zip(("observer","future","density"),cache[w]):same(r[f],d)
    for q in table("yu_split_levels"):
        assert sum(int(q[f])for f in ("never","occasional","complete"))==int(q["n"])
        same(q["loss"],sum(float(q[f])for f in ("observer","future","density")))
        same(q["cell_average"],int(q["cells"])/(12*int(q["n"])))
        same(q["strict"],int(q["complete"])/int(q["n"]))
    assert scalar("yu_split_result")["checked"]==4096
def repeat():
    r=scalar("yv_full_result")
    assert r["n"]==144 and r["grids"]==60 and r["all"]==144*60*r["methods"]
    a=table("yv_full_curve");u=table("yv_full_scores")
    for q in table("yv_full_repeat"):
        method=q["method"];g=q["group"]
        z=sorted([v for v in a if v["method"]==method and v["group"]==g],key=lambda x:int(x["required"]))
        assert len(z)==10 and all(float(x["rate"])+1.e-12>=float(y["rate"])for x,y in zip(z,z[1:]))
        same(z[-1]["expected"],q["full"]);same(z[1]["rate"],q["average_two"])
        same(float(q["cell"])-float(q["average_two"]),sum(float(q[f])for f in ("observer","future","density")))
        for t,j in (("initial","two"),("extra","other"),("all","full")):
            s=pick(u,method=method,subset=t,group=g)
            same(q[j],s["joint"])
        assert int(q["two"])-int(q["lost_extra"])==int(q["full"])
        assert int(q["other"])-int(q["only_extra"])==int(q["full"])
    z=scalar("yw_lever_result")
    assert z["n"]==288 and z["replays"]==3*12*288 and z["projection"]<1.e-8
    v=table("yw_lever_posture")
    for i,k in enumerate(("coarse","equal")):
        a,b=[float(pick(v,group="all",method=k,metric=m)["mean"])for m in ("null_power","total_power")]
        same(a/b,z["share"][i])
    for v in table("yr_test_trigger"):
        assert int(v["flagged"])+int(v["missed"])==int(v["risky"])
        assert int(v["flagged"])+int(v["false"])==int(v["activation"])
def timing():
    rows=table("ym_actual_dispatch");z=scalar("ym_actual_result")
    assert z["cases"]==len(rows)==96*3 and z["steps"]==64*len(rows)
    assert z["lost"]==sum(int(r["misses"])for r in rows)
    assert z["ready"]==sum(int(r["ready"])for r in rows)
    assert z["max_wire"]<1.e-9 and z["max_error"]<1.e-9
    assert len({(r["r"],r["i"])for r in rows})==96
    for v in table("ym_actual_systems"):
        r=[q for q in rows if q["panel"]==v["panel"]and q["method"]==v["method"]]
        assert len(r)==int(v["n"])
        for field in ("ready","joint","task","used","high","offline","offline_all"):
            assert sum(int(u[field])for u in r)==int(v[field])
        assert int(v["failures"])==sum(int(u["misses"])for u in r)
        assert not any(int(u["ready"])and float(u["plan_ms"])>275.00001 for u in r)
def quantile(v,q):
    xs=sorted(float(x)for x in v)
    t=(len(xs)-1)*q;i=int(t)
    return xs[i]+(t-i)*(xs[min(i+1,len(xs)-1)]-xs[i])
def pulse():
    proof=scalar("yx_force_result");rows=table("yx_force_parents")
    assert len(rows)==proof["rows"]==5376 and proof["programs"]==15360
    same(max(float(r["gap"])for r in rows),proof["gap"])
    for v in table("yx_force_bounds"):
        def member(r):
            g=v["group"]
            return g=="all" or (g=="no_clips"and int(r["clips"])==0)or (g=="known"and int(r["parent"])%4<2)or (g=="novel"and int(r["parent"])%4>=2)
        data=[float(r["min_mN"])for r in rows if r["method"]==v["method"]and r["stage"]==v["stage"]and member(r)]
        assert len(data)==int(v["n"])==sum(int(v[t])for t in ("above","below","close"))
        same(sum(data)/len(data),v["mean"]);same(quantile(data,.5),v["median"]);same(quantile(data,.9),v["p90"])
        assert sum(x>10.00005 for x in data)==int(v["above"])
    r=scalar("yy_inject_result");v=table("yy_inject_effects")
    assert r["n"]*r["methods"]*4==r["logical"]==12288 and len(v)==96 and r["gap"]<1.e-7
    for row in v:
        assert 0<=int(row["large"])<=int(row["complete"])<=min(int(row["task_rms"]),int(row["task_peak"]))<=int(row["task"])<=int(row["n"])
        if row["group"]=="all":
            part=[pick(v,group=g,source=row["source"],method=row["method"],factor=row["factor"])for g in ("novel","known")]
            for k in ("task","complete","large","active","predicted","force","slide","bound"):
                assert sum(int(x[k])for x in part)==int(row[k])
    z=scalar("yy_challenge_result")
    assert z["logical"]==34*3*2*2*5 and z["gap"]<1.e-7 and z["independent_systems"]==1
    tests=table("yy_challenge_check")
    for v in table("yy_axis_unions"):
        u=pick(tests,method=v["method"],block="all_settings",subset=v["subset"])
        assert int(u["complete"])==int(v["complete"])and u["task"]==u["draws"]==v["n"]
        assert int(v["failed"])==int(v["only"])+int(v["both"])
        assert int(v["failed"])+int(v["other_only"])+int(v["complete"])==int(u["draws"])
    for v in table("yy_axis_channels"):
        assert 0<=int(v["sole_failure"])<=int(v["draws_failed"])<=int(v["n"])
        assert int(v["draws_failed"])<=int(v["cells"])<=int(v["draws_failed"])*12
def performance():
    new=table("yr_retest_dispatch")
    old={(t["r"],t["i"],t["method"]):t for t in table("ym_actual_dispatch")}
    s=scalar("yr_retest_result")
    assert s["n"]==len(new)==160 and s["ticks"]==64*len(new)
    assert len({(r["r"],r["i"],r["method"])for r in new})==len(new)
    assert {x["method"]for x in new}=={"coarse","hybrid","three"}
    assert s["active"]==sum(int(r["ready"])for r in new)
    assert s["lost"]==sum(int(r["misses"])for r in new)
    assert max(float(r["score_gap"])for r in new)==s["error"]<1.e-9
    assert max(float(r["wire_gap"])for r in new)==s["wire"]<1.e-9
    for q in table("yr_retest_systems"):
        after=[t for t in new if t["panel"]==q["panel"]and t["method"]==q["method"]]
        before=[old[t["r"],t["i"],t["method"]]for t in after]
        assert len(after)==int(q["n"])and not any(int(t["ready"])and float(t["plan_ms"])>275.00001 for t in after)
        for k,v in (("ready","ready"),("used","used"),("joint","full"),("high","high"),("misses","fails")):
            assert sum(int(t[k])for t in after)==int(q[v])
        assert sum(int(t["joint"])for t in before)==int(q["previous_full"])
        assert int(q["ready"])==int(q["previous"])+int(q["gained"])-int(q["lost"])
        for xx,label in ((before,"before"),(after,"after")):
            data=[float(v["plan_ms"])for v in xx];same(quantile(data,.5),q[label+"_median"]);same(quantile(data,.95),q[label+"95"])
    a=scalar("yr_fast_result")
    assert a["valid"]==a["n"]==1728 and a["max_output"]==a["max_proof"]==0
def suffix():
    v=table("yv_order_variance")
    assert len(v)==450
    for r in v:
        m=int(r["actions"]);n=int(r["streams"])
        assert n==int(r["systems"])*6 and int(r["trials"])==45*n*math.comb(m,2)
        assert 0<=int(r["changed"])<=int(r["decisive"])<=int(r["trials"])
        assert 0<=int(r["any_change"])<=n*math.comb(m,2)
        def energy(a,b):assert math.isclose(float(a),float(b),abs_tol=1.e-23,rel_tol=1.e-8)
        energy(r["energy"],float(r["shared"])+float(r["residual"]))
        energy(r["total_diff"],float(r["persistent"])+float(r["random"]))
        energy(r["random"],float(r["residual"])*2.*m/(m-1)*10./9.)
    for t in table("yv_option_flip"):
        p=pick(v,group=t["group"],panel=t["panel"],metric=t["metric"])
        assert p["changed"]==t["reversed"]and p["decisive"]==t["decisive"]
        same(int(t["reversed"])/int(t["decisive"]),t["rate"])
    spots=table("yv_option_ceiling")
    for t in spots:
        assert 0<=int(t["fixed"])<=int(t["history"])<=int(t["suffix"])<=int(t["unlimited"])<=int(t["n"])
    for t in table("yv_option_transfer"):
        assert int(t["offered"])+int(t["no_start"])==int(t["n"])
        assert int(t["offered"])==sum(int(t[f])for f in ("transferred","other_available","none_available"))
        for subset,keys in (("initial",("offered",)),("all",("transferred","other_available"))):
            q=pick(spots,group=t["group"],panel=t["panel"],metric="full",subset=subset)
            assert int(q["fixed"])==sum(int(t[f])for f in keys)
    u=table("yv_full_scores")
    for t in table("yv_order_paired"):
        assert sum(int(t[k])for k in ("left","right","both","neither"))==int(t["n"])
        for label,which in (("left","method"),("right","other")):
            g={"all":"all","known":"fit_family","novel":"new_family"}[t["group"]]
            a=pick(u,method=t[which],group=g,subset="all")
            assert int(a["joint"])==int(t[label])+int(t["both"])
    a=scalar("yy_signal_result")
    assert a["systems"]==1 and a["draws"]==32 and a["reproduced"]<1.e-7 and a["logical"]==3456
    t=table("yy_signal_scores")
    for q in t:
        assert int(q["complete"])==int(q["with_ideal"])+int(q["only_here"])
        assert int(q["with_ideal"])+int(q["lost_ideal"])==int(pick(t,method="ideal")["complete"])
        if q["method"]in ("hold","ideal","online","physical"):
            y=pick(table("yy_challenge_check"),block="all_settings",subset="new",method=q["method"])
            for f,h in (("task","task"),("complete","complete"),("large","large"),("cells","cases"),("high","over5"),("slide_mN","slide_mN")):
                same(q[f],y[h])
def finite():
    old=table("yy_wire_errors");new=table("yy_model_errors")
    a,b=scalar("yy_wire_result"),scalar("yy_model_result")
    assert a["n"]==b["n"]==96 and a["rollouts"]==3840 and b["predictions"]==5760
    assert len(old)==a["rows"]==400 and b["rows"]==len(new)==240
    assert a["gap"]<1.e-7 and b["gap"]<1.e-15
    for v in new:
        args={f:v[f]for f in ("method","unit","factor")}
        if v["group"]=="all":
            z=[pick(new,group=g,**args)for g in ("known","novel")]
            same(v["average"],sum(float(t["average"])for t in z)/2.)
            assert int(v["n"])==sum(int(r["n"])for r in z)
        if v["method"]in ("estimate","physics"):
            w=pick(old,group=v["group"],**args)
            for f in ("average","median","p90"):same(v[f],w[f])
    for v in old:
        assert float(v["mse"])+1.e-12>=float(v["average"])**2*(1.-1.e-10)
    d=table("yy_signal_scores");r=scalar("yy_signal_result")
    assert r["counterfactual_command"]==r["counterfactual_score"]==0.
    assert pick(d,method="same")["complete"]==pick(d,method="ideal")["complete"]
def closed():
    a=scalar("yy_loop_result");v=table("yy_loop_scores");orig=table("yv_full_scores")
    assert a["calls"]==a["baselines"]==144*60 and a["gap"]<1.e-9 and len(v)==12
    for t in v:
        n=int(t["n"]);q=int(t["joint"])
        assert 0<=int(t["only"])<=q<=int(t["task"])<=n
        assert 0<=int(t["large"])<=q and q*(12 if t["subset"]=="initial"else 60)<=int(t["cells"])
        if t["method"]=="coarse":
            g={"novel":"new_family","known":"fit_family","all":"all"}[t["group"]]
            z=pick(orig,subset=t["subset"],group=g,method="coarse")
            for f in ("joint","large","task","n"):assert int(t[f])==int(z[f])
            assert int(t["high"])==int(z["over5"])
            same(t["slide_mN"],1000.*float(z["slide_N"]))
            b=pick(v,method="finite",subset=t["subset"],group=t["group"])
            assert q-int(t["only"])==int(b["joint"])-int(b["only"])
        if t["group"]=="all":
            parts=[pick(v,group=g,method=t["method"],subset=t["subset"])for g in ("known","novel")]
            for f in ("joint","task","high","n","large","cells","only"):assert int(t[f])==sum(int(r[f])for r in parts)
            for f in ("wire_urad","slide_mN"):same(t[f],sum(float(r[f])for r in parts)/2.)
def check(partial=False):
    fit();algebra();axial();accepted=arms(partial)
    if partial:return
    pooled(accepted);repeat();timing();pulse();performance();suffix();finite();closed()
if __name__=="__main__":check(True)
