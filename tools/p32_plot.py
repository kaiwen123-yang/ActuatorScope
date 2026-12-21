"""A deterministic decision and timing figure from published CSVs, without fitted weights."""
import argparse,csv,xml.etree.ElementTree as ET
from html import escape
from p26_score import RES


def rows(k):
    with (RES/f"p32_{k}.csv").open(encoding="utf8") as f:return list(csv.DictReader(f))


def plot():
    ink="#132f44";teal="#006c60";muted="#526b7b";orange="#ac461b";rule="#d5e2e7"
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="950" viewBox="0 0 1220 950" role="img">',
      '<title>P32 控制对照及计算超期。代价差为负表示改善。</title>',
      '<rect width="1220" height="950" fill="#f1f5f6"/>',
      '<g font-family="Noto Sans CJK SC,Microsoft YaHei,PingFang SC,Arial,sans-serif">']
    def txt(x,y,v,size=16,color=ink,bold=400,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{bold}">{escape(str(v))}</text>')
    def line(x,y,x1,y1,c=rule,n=1):
        out.append(f'<path d="M{x:.2f} {y:.2f} L{x1:.2f} {y1:.2f}" stroke="{c}" stroke-width="{n}" fill="none"/>')
    def dot(x,y,c,r=5):out.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{c}"/>')
    for y,h in ((96,512),(625,278)):
        out.append(f'<rect x="24" y="{y}" width="1172" height="{h}" fill="white" rx="12"/>')
    txt(40,43,"P32    |    联合辨识能否改善选案，快路径能否按时交付",27,ink,700)
    txt(41,76,"每行按 256 个独立父工况配对。点为平均代价差，线为 95% 区间。负值表示改善，单位为 mrad 等价。",17,muted)
    primary=rows("gates");extra=rows("replica_detail")
    labels=[("17 ms  ·  主试验","联合更新  −  仅权重","joint"),("17 ms  ·  主试验","整段读出  −  原策略","whole"),
            ("20 ms  ·  独立复核","六拍读出  −  原策略","six"),("20 ms  ·  独立复核","联合  −  仅权重，均加六拍","joint_six")]
    items=[]
    for j,(phase,title,model) in enumerate(labels):
        for key,label in (("matched","标称与重载"),("shift","传动偏移")):
            if j<2:
                entry,=[r for r in primary if r["load"]==key and r["model"]==model]
                p,=[r for r in rows("pairs") if r["trial"]=="due17" and r["panel"]==key and r["metric"]=="total"
                      and r["model"]==model and r["reference"]==entry["reference"]]
                x=float(p["difference"]);l=float(p["lo"]);h=float(p["hi"])
            else:
                entry,=[r for r in extra if r["load"]==key and r["model"]==model and r["primary"]=="1"]
                x=float(entry["delta"]);l=float(entry["lo"]);h=float(entry["hi"])
            items.append((j,key,phase,title,label,x,l,h,float(entry["tail_delta"])))
    lim=max(.25,max(max(abs(t[6]),abs(t[7])) for t in items)*1.08)
    def cx(v):return 602+v*179/lim
    for pos,title in ((53,"对照"),(295,"开发工况"),(507,"平均代价差"),(816,"差值  [95% 区间]"),(1048,"最差 13 父差")):txt(pos,136,title,17,ink,600)
    for v in (-lim,-lim/2,0,lim/2,lim):
        line(cx(v),173,cx(v),553,muted if v==0 else rule,2 if v==0 else 1)
        txt(cx(v),163,"0" if v==0 else f"{v:+.2f}",14,muted,400,"middle")
    for idx,(j,key,phase,title,label,x,l,h,tail) in enumerate(items):
        assert l<=x<=h
        y=195+idx*47+j*8
        if not idx%2:
            if idx:line(45,y-28,1175,y-28)
            txt(50,y+4,phase,15,muted,600);txt(50,y+34,title,17,ink,600)
        c=teal if h<0 else orange if l>0 else muted
        txt(296,y+6,label,16)
        line(cx(l),y,cx(h),y,c,3)
        for k in (l,h):line(cx(k),y-6,cx(k),y+6,c,2)
        dot(cx(x),y,c,5)
        txt(898,y+6,f"{x:+.3f}  [{l:+.3f}, {h:+.3f}]",16,c,600,"middle")
        txt(1102,y+6,f"{tail:+.3f}",17,orange if tail>0 else teal,600,"middle")
    txt(49,585,"尾部按各自代价排序。追加复核使用新的模拟根。两个阶段的控制周期和对照条件不同，不能把两阶段的均值直接相减。",16,muted)
    txt(48,662,"D57    |    后台辨识开启时，从计划释放到选案输出",22,ink,700)
    txt(48,691,"每行按该周期的时间预算归一化。圆点为中位响应，线段右端为 P99。竖线表示刚好用完整个周期。",16,muted)
    for x,label in ((286,"0"),(581,"一个周期"),(728,"1.5 倍")):
        line(x,730,x,882,orange if x==581 else rule,2 if x==581 else 1)
        txt(x,722,label,14,muted,400,"middle")
    txt(897,722,"中位 / P99 (ms)",16,muted,500,"middle");txt(1100,722,"超期 / 总数",16,muted,500,"middle")
    cases=[r for r in rows("latency") if r["test"]=="overlap_response"]
    assert len(cases)==4
    for j,r in enumerate(cases):
        h=int(r["period"]);med=float(r["median"]);p=float(r["p99"])
        l=286+med*295/h;right=286+p*295/h
        assert l<=right<780
        y=748+39*j
        txt(49,y+6,f'{h} ms   ·   '+("首测" if r["phase"]=="primary" else "复测"),17)
        line(l,y,min(right,581),y,teal,4)
        if right>581:line(581,y,right,y,orange,4)
        dot(l,y,ink);line(right,y-6,right,y+6,ink,2)
        txt(897,y+6,f"{med:.2f} / {p:.2f}",17,ink,500,"middle")
        txt(1102,y+6,r["over_period"]+" / "+r["n"],17,orange if int(r["over_period"]) else teal,600,"middle")
    txt(43,932,"D57 共享主机，无电机和总线。表中不包括慢进程的准备时间。运行中接入新物理状态的首拍计时另见切换表。",16,muted)
    out.append("</g></svg>")
    content="\n".join(out)+"\n"
    ET.fromstring(content)
    return content


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    f=RES/"p32_overview.svg";value=plot()
    if p.parse_args().check:assert f.read_text(encoding="utf8")==value
    else:f.write_bytes(value.encode())
    print("PASS P32 figure")
