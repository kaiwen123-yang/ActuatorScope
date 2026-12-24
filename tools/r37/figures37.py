"""Rebuild the two publication-independent R37 charts from the public CSV tables.
Standard library only, no trajectory, training weight, accelerator, or network access.
"""
from pathlib import Path
import csv
import hashlib
from html import escape
from xml.etree import ElementTree as ET
from statistics import mean

E=Path(__file__).resolve().parents[2]/'experiments'/'r37'
INK='#112D3E'
AQUA='#00735D'
RUST='#A53C15'
SOFT='#506677'
BLUE='#275FC4'
PALE='#F2F6F8'
GRID='#D7E3E8'
PAPER='#FFFFFF'


def rows(file):
    with (E/(file+'.csv')).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


class SVG:
    def __init__(self,w,h,title,desc):
        self.w,self.h=w,h
        self.a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
            '<title id="title">'+escape(title)+'</title>','<desc id="desc">'+escape(desc)+'</desc>',
            '<style>text{font-family:Inter,"Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}</style>']
        self.rect(0,0,w,h,PAPER)

    def rect(self,x,y,w,h,fill,rx=0):
        assert x>=0 and x+w<=self.w and y>=0 and y+h<=self.h
        self.a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{rx}"/>')

    def txt(self,x,y,label,sz=18,fill=INK,anchor='start',weight=400):
        assert 0<=x<=self.w and 0<=y<=self.h
        self.a.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{sz}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def line(self,x,y,u,v,stroke=GRID,width=1):
        assert min(x,u,y,v)>=0 and max(x,u)<=self.w and max(y,v)<=self.h
        self.a.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"/>')

    def point(self,x,y,color,style='solid',r=6):
        if style=='box':
            self.rect(round(x-r,2),y-r,2*r,2*r,color)
        else:
            inside=PAPER if style=='open'else color
            self.a.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{inside}" stroke="{color}" stroke-width="2.6"/>')

    def emit(self,key):
        data='\n'.join(self.a+['</svg>'])+'\n'
        ET.fromstring(data)
        f=E/(key+'.svg')
        f.write_bytes(data.encode())
        print(f.name,len(data.encode()),hashlib.sha256(f.read_bytes()).hexdigest()[:14])


def paired():
    title='相同观测下，port 在哪些任务比 GRU 更准？'
    g=SVG(1260,1490,title,'25 项直接配对。横轴向右有利于 port。P1 两项交互与 P2 一项轨迹的同时下界超过零。')
    g.rect(0,0,1260,9,AQUA)
    g.txt(48,49,'ACTUATORSCOPE    /    R37     ·     B1     /     01',16,SOFT,weight=700)
    g.txt(48,101,title,35,weight=700)
    g.txt(48,140,'比较相同的设备父。点为 GRU 误差减 port 误差，线段为各自家族同时校正的双侧区间，单位 mrad。',19,SOFT)
    for j,(color,form,label) in enumerate([(AQUA,'solid','区间在零右侧'),(SOFT,'open','含零'),(RUST,'box','区间在零左侧')]):
        x=[59,300,457][j]
        g.point(x,181,color,form)
        g.txt(x+17,187,label,17,INK)
    g.txt(1207,187,'三种子先在父内平均',17,SOFT,'end')
    bands=[('P1','effect','七个动作作用差',('id','heavy','idle','post','long','truechange','matched')),
           ('P1','q','给定命令的负载角轨迹',('id','heavy','idle','post','long','truechange','matched')),
           ('P1','interaction','两个机理之间的响应差',('idle','post','long')),
           ('P2','q50','未见反馈律的负载角轨迹',('feedback','challenge','restart','future')),
           ('P2','track_mrad','未见反馈律的回合跟踪代价',('feedback','challenge','restart','future'))]
    labels={'id':'混合','heavy':'重载组合','idle':'未重启','post':'重启五拍','long':'长静置后重启',
            'truechange':'静置中换载','matched':'匹配机理','feedback':'混合','challenge':'重载组合',
            'restart':'静置四变后重启','future':'未来才变'}
    table={(x['group'],x['metric']):x for x in rows('primary_paired')if x['other']=='gru37'}
    assert len(table)==25
    scale=lambda v:270+(v+.30)*880.
    for j in range(-3,5):
        x=scale(j/10.)
        g.txt(x,229,'0' if not j else f'{j/10.:+.1f}',16,SOFT,'middle')
    g.txt(1080,230,'差值',17,SOFT,'end')
    g.txt(1206,230,'下界',17,SOFT,'end')
    cy=252
    for stage,metric,heading,groups in bands:
        g.rect(39,cy,1182,37,PALE,4)
        g.txt(54,cy+25,stage+'   '+heading,18,INK,weight=700)
        g.txt(1204,cy+25,'每组 '+('1024' if stage=='P1' else '512')+' 个独立父',16,SOFT,'end')
        cy+=38
        for j in range(-3,5):
            g.line(scale(j/10.),cy,scale(j/10.),cy+36*len(groups),SOFT if j==0 else GRID,1.7 if j==0 else 1)
        for tag in groups:
            r=table[tag,metric]
            x,lo=float(r['gain']),float(r['lower'])
            hi=x+x-lo
            assert -.30<lo<=x<=hi<.45
            color,form=((AQUA,'solid')if lo>0 else ((RUST,'box') if hi<0 else (SOFT,'open')))
            g.txt(56,cy+24,labels[tag],17)
            g.line(scale(lo),cy+18,scale(hi),cy+18,color,2.6)
            for v in (lo,hi):
                g.line(scale(v),cy+13,scale(v),cy+23,color,2)
            g.point(scale(x),cy+18,color,form,5)
            g.txt(1080,cy+24,f'{x:+.4f}',17,color,'end',700)
            g.txt(1206,cy+24,f'{lo:+.4f}',17,INK,'end')
            cy+=36
        cy+=10
    g.line(48,cy+3,1212,cy+3)
    g.txt(48,cy+34,'P1 校正 68 项，P2 校正 40 项。图中仅列其中直接对同信息 GRU 的 17 项和 8 项。',18,SOFT)
    g.txt(48,cy+65,'重启后的交互误差比 GRU 小，仍高于零交互。具体对照见 primary.md 和 split_zero.csv。',17,SOFT)
    g.emit('b1_paired')


def burden():
    title='在同一组任务里，跟踪改善和负担怎样一起变化？'
    g=SVG(1220,840,title,'固定参考整形和模型，分别只用采样检查或同时加帧内检查。选择后者时四个模型的负担增加率和平均跟踪改善量都下降。')
    g.rect(0,0,1220,9,BLUE)
    g.txt(48,48,'ACTUATORSCOPE    /    R37     ·     C6     /     02',16,SOFT,weight=700)
    g.txt(48,101,title,35,weight=700)
    g.txt(48,143,'5 项任务各 256 父，按同一初态、噪声与参考独立执行 20 拍。两种筛选都用 17 个反馈候选。',19,SOFT)
    g.point(59,185,SOFT,'open')
    g.txt(77,192,'只在采样时刻检查',17)
    g.point(358,185,BLUE)
    g.txt(376,192,'采样与帧内都检查',17)
    g.txt(1170,192,'每个父任一臂负担增加即计入',17,SOFT,'end')
    data=rows('dense_interval')
    entries=(('port','port'),('gru37','同信息 GRU'),('equal','旧 equal'),('cloud','物理分支'))
    g.rect(38,220,1143,74,PALE,5)
    g.txt(55,264,'估计器',19,INK,weight=700)
    for x,label,d in [(196,'跟踪改善量（mrad）','越大越好 →'),(698,'负担增加率（%）','← 越小越好')]:
        g.txt(x,252,label,20,INK,weight=700)
        g.txt(x,278,d,16,SOFT)
    for j,(field,start,lo,hi,inc)in enumerate([('gain_mrad',203,1.75,2.75,.25),('any_failed',707,15,35,5)]):
        scale=lambda v:start+(v-lo)/(hi-lo)*420.
        for i in range(5):
            point=lo+inc*i
            x=scale(point)
            g.line(x,331,x,709)
            g.txt(x,320,f'{point:.2f}' if j==0 else f'{point:.0f}%',16,SOFT,'middle')
        for k,(method,label)in enumerate(entries):
            cy=376+k*95
            if not j:
                g.txt(56,cy+6,label,18,INK,weight=700)
            values=[mean(float(r[field])for r in data if r['name']==method and r['rule']==mode)
                    *(100. if j else 1.)for mode in ('sample','both')]
            a,b=values
            assert lo<b<a<hi
            g.line(scale(b),cy,scale(a),cy,'#9CB2C8',4)
            g.point(scale(b),cy,BLUE,'solid',6)
            g.point(scale(a),cy,SOFT,'open',6)
            g.txt(scale(a),cy-15,(f'{a:.2f}%'if j else f'{a:.3f}'),17,SOFT,'middle',600)
            g.txt(scale(b),cy+28,(f'{b:.2f}%' if j else f'{b:.3f}'),17,BLUE,'middle',700)
    g.line(47,729,1171,729)
    def difference(key):
        sample,both=[mean(float(v[key])for v in data if v['name']=='port'and v['rule']==s)
                     for s in ('sample','both')]
        return sample-both
    g.txt(48,763,f"port 的负担增加率降低 {100.*difference('any_failed'):.2f} 个百分点，平均跟踪改善减少 {difference('gain_mrad'):.4f} mrad。",20,INK,weight=700)
    g.txt(48,800,'负担包括电流与轴矩峰值和 RMS。基准是相同目标下的 dev，数值容差不等于设备安全限值。',17,SOFT)
    g.emit('c6_tradeoff')


if __name__=='__main__':
    paired()
    burden()
