"""Deterministic two-endpoint figure from the public P33 tables."""
import argparse,csv
from html import escape
from xml.etree import ElementTree as ET
from p33_tables import RES


def rows(key):
    with (RES/f"p33_{key}.csv").open(encoding="utf8") as f:return list(csv.DictReader(f))


def plot():
    ink="#132f44";ok="#00725f";warn="#a8431c";muted="#52677a";grid="#d4e0e8"
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="918" viewBox="0 0 1220 918" role="img">',
         '<title>P33 相对仅权重的动作差和控制代价，六拍风险预算在两批开发组的仿真表现</title>',
         '<rect width="1220" height="918" fill="#f3f7f8"/>',
         '<g font-family="Noto Sans CJK SC,Microsoft YaHei,PingFang SC,Arial,sans-serif">']
    def tx(x,y,text,size=16,c=ink,bold=400,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{bold}" text-anchor="{anchor}">{escape(str(text))}</text>')
    def line(x,y,u,v,c=grid,width=1):
        out.append(f'<path d="M{x:.2f} {y} L{u:.2f} {v}" stroke="{c}" stroke-width="{width}" fill="none"/>')
    def point(x,y,c,r=5):out.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{c}"/>')
    for y,h in ((93,434),(542,331)):
        out.append(f'<rect x="24" y="{y}" width="1172" height="{h}" rx="12" fill="white"/>')
    tx(42,46,"P33   |   动作响应预测更准，控制代价仍可能升高",28,ink,700)
    tx(42,76,"相对仅学习权重的三目标控制器。点为平均变化，横线为 95% 配对区间。负值代表改善。每行 256 个独立父工况。",16,muted)
    tx(48,131,"物理更新",18,ink,700);tx(199,131,"负载",18,ink,700)
    data=rows("model_pairs")
    models=[("joint","P32 原联合"),("drive","仅驱动"),("mech","仅机械"),("both","P33 局部联合")]
    for pos,label,metric in ((320,"七案动作差 RMS 变化 (mrad)","action_mrad"),(763,"整段控制代价变化 (mrad 等价)","total")):
        tx(pos+165,131,label,17,ink,700,"middle")
        def cx(k):return pos+180+k*865
        for r in (-.2,-.1,0,.1,.15):
            line(cx(r),168,cx(r),479,muted if not r else grid,2 if not r else 1)
            tx(cx(r),158,f"{r:+g}" if r else "0",14,muted,400,"middle")
        for i,(name,title) in enumerate(models):
            for j,(view,group) in enumerate((("matched","合并"),("shift","偏移"))):
                y=187+81*i+35*j
                if pos==320:
                    if not j:
                        tx(47,y+23,title,16,ink,600)
                        if i:line(40,y-22,1180,y-22)
                    tx(197,y+5,group,16,muted)
                a,=[r for r in data if r["model"]==name and r["reference"]=="weight" and r["panel"]==view and r["metric"]==metric]
                lo,x,hi=(float(a[k]) for k in ("lo","difference","hi"))
                assert -.207<lo<=x<=hi<.17
                col=ok if hi<0 else warn if lo>0 else muted
                line(cx(lo),y,cx(hi),y,col,3)
                for k in (lo,hi):line(cx(k),y-5,cx(k),y+5,col,2)
                point(cx(x),y,col)
                tx(pos+388,y+5,f"{x:+.3f}",16,col,600,"end")
    tx(47,509,"合并组使用同父的标称与重载，偏移组另加传动变化和外力。颜色只标区间方向。次级比较没有进行多重校正。",15,muted)
    tx(47,582,"受限六拍降低了大额退步次数，首批偏移的最差 13 父仍有损失",23,ink,700)
    tx(47,613,"相对精简策略额外损失超过 1 mrad 等价的父数。灰色为未筛选六拍，绿色为受限六拍。最右列与未筛选六拍比较。",16,muted)
    tx(48,654,"开发组",16,ink,600)
    tx(400,654,"每组共 256 父",16,ink,600,"middle")
    tx(794,654,"平均代价差，相对精简",16,ink,600,"middle")
    tx(1058,654,"最差 13 父差，相对未筛选",16,ink,600,"middle")
    cases=rows("veto")
    for i,(phase,view,name) in enumerate([("initial","matched","首批 · 合并"),("initial","shift","首批 · 偏移"),
                              ("repeat","matched","复核 · 合并"),("repeat","shift","复核 · 偏移")]):
        y=690+41*i
        tx(48,y+5,name,17)
        def get(q):
            r,=[v for v in cases if v["phase"]==phase and v["load"]==view and float(v["q"])==q]
            return r
        raw=get(1.);budget=get(.5)
        n,k=int(raw["harm1"]),int(budget["harm1"])
        for v,c,h in [(n,"#90a3b3",y-6),(k,ok,y+6)]:
            line(214,h,214+v*27,h,c,7);point(214+v*27,h,c,4)
        tx(604,y+6,f"{n} → {k}",17,ink,600,"middle")
        tx(794,y+6,f'{float(budget["cost_delta"]):+.4f}',17,ok,600,"middle")
        gap=float(budget["extra_vs_six"])
        tx(1058,y+6,f"{gap:+.4f}",17,ok if gap<0 else warn,600,"middle")
    tx(48,853,"校准分位数固定于旧数据。最差 13 父按各方法独立排序，和同父的大额退步数衡量不同问题。",15,muted)
    tx(45,902,"单轴 L2 开发仿真，20 ms 控制周期，200 ms 任务。未进行实物带载闭环。",16,muted)
    out.append("</g></svg>")
    s="\n".join(out)+"\n";ET.fromstring(s)
    return s


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    dest=RES/"p33_overview.svg";s=plot()
    if p.parse_args().check:assert dest.read_text(encoding="utf8")==s
    else:dest.write_bytes(s.encode())
    print("PASS P33 figure")
