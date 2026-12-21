"""Render public paired scores and D57 response times as a standalone SVG."""
import argparse,csv
from html import escape
from xml.etree import ElementTree as ET
from p26_score import RES


def rows(key):
    with (RES/f"p31_{key}.csv").open(encoding="utf8") as stream:return list(csv.DictReader(stream))


def plot():
    ink="#112e45";gray="#50677b";teal="#006e62";amber="#ab431f";rule="#d8e3e8"
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="870" viewBox="0 0 1200 870" role="img">',
         '<title>P31 代价差配对区间、最差 13 父代价差和 D57 计算时间</title>',
         '<rect width="1200" height="870" fill="#f1f5f6"/>',
         '<g font-family="Noto Sans CJK SC,Microsoft YaHei,PingFang SC,Arial,sans-serif">']
    def tx(x,y,v,sz=17,c=ink,w=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" text-anchor="{anchor}" fill="{c}">{escape(v)}</text>')
    def line(x,y,x1,y1,c=rule,width=1):
        svg.append(f'<path d="M{x:.2f} {y} L{x1:.2f} {y1}" stroke="{c}" stroke-width="{width}" fill="none"/>')
    def point(x,y,c,r=5):
        svg.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{c}"/>')
    for y,h in ((104,408),(530,304)):
        svg.append(f'<rect x="24" y="{y}" width="1152" height="{h}" fill="white" rx="12"/>')
    tx(42,47,"P31    |    三拍价值能改变决策，平均收益仍受负载影响",28,ink,700)
    tx(43,82,"单轴仿真，200 ms 任务。每行 256 个父工况，配对重抽 10,000 次。相同初始状态的多次试验只计一个父。",17,gray)
    tx(48,142,"工况与风险头",18,ink,700);tx(445,142,"相对三目标物理基线的综合代价差",18,ink,700,"middle")
    tx(860,142,"均值差  [95% 区间]",17,ink,700,"middle");tx(1083,142,"最差 13 父差",17,ink,700,"middle")
    def cx(value):return 300+(value+.35)*600
    for x in (-.3,-.2,-.1,0,.1,.2,.3):
        line(cx(x),179,cx(x),460,gray if x==0 else rule,2 if x==0 else 1)
        tx(cx(x),170,f"{x:+.1f}" if x else "0",14,gray,400,"middle")
    spec=[("轻载 ×0.65","light"),("标称 ×1","nominal"),("重载 ×1.65","heavy"),
          ("同父三负载合并","matched"),("重载及传动偏移","shift"),("新重载","heavy"),("新重载加脉冲","pulse")]
    for i,(label,key) in enumerate(spec):
        src,name=("control","risk") if i<5 else ("confirm","blind")
        r,=[v for v in rows(src+"_pairs") if (v["panel"],v["metric"],v["model"],v["reference"])==(key,"total",name,"base")]
        data={v["model"]:float(v["tail13"]) for v in rows(src+"_summary") if v["load"]==key}
        tail=data[name]-data["base"]
        lo,x,hi=(float(r[k]) for k in ("lo","difference","hi"))
        assert -.35<lo<=x<=hi<.35
        c=teal if hi<0 else gray;y=200+39*i+10*(i>=5)
        if i==5:line(47,y-25,1155,y-25)
        tx(48,y+6,label,17);tx(258,y+6,"完整" if i<5 else "精简",15,gray,400,"end")
        line(cx(lo),y,cx(hi),y,c,3)
        for p in (lo,hi):line(cx(p),y-6,cx(p),y+6,c,2)
        point(cx(x),y,c,6)
        tx(860,y+6,f"{x:+.3f}  [{lo:+.3f}, {hi:+.3f}]",16,c,600,"middle")
        tx(1083,y+6,f"{tail:+.3f}",17,amber if tail>0 else teal,600,"middle")
    tx(48,491,"单位为 mrad 等价，负值代表改善。最差 13 父按各策略自己的代价排序。后两行是追加复核，共用一批新工况。",16,gray)
    tx(48,568,"D57    |    保留状态后的典型耗时与长尾",23,ink,700)
    tx(48,600,"圆点为中位数，横线右端为 P99。竖线为 17 ms 周期。含完整历史重建的初始化中位数为 121.03 ms，另计。",16,gray)
    timing={(v["phase"],v["test"]):v for v in rows("timing")}
    def ms(x):return 284+x*7
    for x in (0,17,35,50,65):
        line(ms(x),639,ms(x),792,amber if x==17 else rule,2 if x==17 else 1)
        tx(ms(x),630,str(x)+" ms",14,amber if x==17 else gray,400,"middle")
    tx(865,630,"中位 / P99 (ms)",16,gray,500,"middle");tx(1083,630,"超期 / 全部",16,gray,500,"middle")
    for j,(key,label) in enumerate([(("after","base"),"连续调用 · 物理"),(("after","risk"),"连续调用 · 完整风险"),
                  (("post","response"),"定周期 · 后测"),(("busy","response"),"定周期 · 并行")]):
        v=timing[key];a,b=(float(v[k]) for k in ("p50_ms","p99_ms"))
        assert 0<=a<=b<=65
        y=659+39*j
        tx(48,y+6,label)
        if a<17:line(ms(a),y,ms(min(17,b)),y,teal,4)
        if b>17:line(ms(max(a,17)),y,ms(b),y,amber,4)
        point(ms(a),y,ink,6);line(ms(b),y-6,ms(b),y+6,ink,2)
        tx(865,y+6,f"{a:.2f} / {b:.2f}",17,ink,500,"middle")
        tx(1083,y+6,f'{int(v["late17"]):,} / {int(v["n"]):,}',17,amber,600,"middle")
    tx(48,818,"定周期按计划到输出计时，使用 AK60 实录收包间隔和模拟反馈。共享主机离线测量，未包含设备通信。",16,gray)
    svg.append("</g></svg>")
    value="\n".join(svg)+"\n";ET.fromstring(value)
    return value


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    dest=RES/"p31_summary.svg";value=plot()
    if p.parse_args().check:assert dest.read_text(encoding="utf8")==value
    else:dest.write_bytes(value.encode("utf8"))
    print("PASS summary figure")
