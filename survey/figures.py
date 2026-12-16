"""Edit lineage.drawio and workflow.drawio directly. --charts regenerates quantitative pages from the tables."""
from pathlib import Path
from xml.etree import ElementTree as ET
from copy import deepcopy
import math, csv, json, argparse, subprocess, tempfile

base=Path(__file__).resolve().parent
src=base/'drawio'
out=base/'figures'
out.mkdir(exist_ok=True)
palette=base/'data/palette.json'
colors=json.loads(palette.read_text())['semantic']
master=ET.parse(src/'workflow.drawio').getroot()
names=['lineage','workflow','scopes','coverage','baseline','feedback','serving','contexts']

def read(file):
    with (base/(file+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(root,path):
    ET.indent(root)
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)

class Plate:
    def __init__(self,name,title,claim,height,hues):
        self.name=name
        self.xml=deepcopy(master)
        self.xml.attrib.update({'data-title':title,'data-claim':claim,'data-description':claim,
            'data-semantic-colors':','.join(colors[k] for k in hues),'data-semantic-color-count':str(len(hues)),
            'data-icon-families':'','data-icon-family-count':'0',
            'data-paper-palette-sha256':master.get('data-paper-palette-sha256')})
        self.xml.find('diagram').attrib.update(id='plot-'+name,name=title)
        model=self.xml.find('.//mxGraphModel')
        model.set('pageHeight',str(height))
        self.root=model.find('root')
        for e in list(self.root):
            if e.get('id') not in ('0','1','canvas-bounds'):
                self.root.remove(e)
        self.root.find(".//mxCell[@id='canvas-bounds']/mxGeometry").set('height',str(height))
    def cell(self,x,y,w,h,style,value='',key=None):
        el=ET.SubElement(self.root,'mxCell',id=key or f'{self.name}-{len(self.root)}',value=str(value),style=style,vertex='1',parent='1')
        ET.SubElement(el,'mxGeometry',{'as':'geometry',**{k:str(round(v,3)) for k,v in zip(['x','y','width','height'],[x,y,w,h])}})
        return el
    def text(self,x,y,w,value,size=19,c='ink',align='center',bold=False,key=None):
        size=18 if size<=19 else 20 if size<=22 else 23
        return self.cell(x,y-15,w,30,f'text;html=0;strokeColor=none;fillColor=none;fontFamily=Arial;fontColor={colors[c]};fontSize={size};fontStyle={int(bold)};align={align};verticalAlign=middle;spacing=0;whiteSpace=nowrap;',value,key)
    def rect(self,x,y,w,h,c,opacity=100,style=''):
        return self.cell(x,y,w,h,f'rect;strokeColor=none;fillColor={colors[c]};fillOpacity={opacity};'+style)
    def line(self,x,y,X,Y,c='stroke',width=2):
        if X==x:return self.rect(x-width/2,min(y,Y),width,abs(Y-y),c)
        dx,dy=X-x,Y-y
        L=math.hypot(dx,dy)
        return self.rect((x+X-L)/2,(y+Y-width)/2,L,width,c,style=f'rotation={math.degrees(math.atan2(dy,dx)):.5f};')
    def head(self,x,w,caption):
        t=self.text(x,20,w,caption,23,'ink','left',True)
        if self.root.find(".//mxCell[@data-node='1']") is None:
            t.set('data-node','1')
            t.set('data-kind','chart-title')
        self.line(x,44,x+w,44,'ink',2)
    def save(self):
        write(self.xml,src/(self.name+'.drawio'))

def scopes():
    p=Plate('scopes','Four scopes in attention','The same attention workload admits four distinct optimization decisions.',520,['accent','secondary'])
    def panel(x,y,t):
        p.text(x,y,466,t,23,'ink','left',True)
        p.line(x,y+24,x+466,y+24,'ink',2)
    def block(x,y,w,h,t,role='accent'):
        p.rect(x,y,w,h,role,14)
        p.rect(x,y,w,3,role)
        p.text(x,y+h/2,w,t,19,'ink',bold=True)
    p.head(6,466,'a    Knob   /   Change tile dimensions')
    for i in range(2):
        x=33+i*259
        for j in range(4):
            for k in range(8):
                p.rect(x+19*k,72+j*27,17,25,'accent' if j<2 and k<2+2*i else 'neutral',100 if j<2 and k<2+2*i else 18)
        p.text(x-27,210,203,['32 × 32','32 × 64'][i],20,'ink',bold=True)
    p.text(191,123,91,'→',23,'ink',bold=True)
    panel(527,20,'b    Kernel   /   Pipeline the tile loop')
    for i,lab in enumerate(['Stage','Load K, V','Update']):
        p.text(529,77+55*i,116,lab,19,'muted' if not i else 'ink','left',i!=0)
    for i in range(4):
        p.text(643+86*i,77,80,i+1,19,'muted')
        if i<3:
            block(643+86*i,108,80,46,'Tile '+str(i+1))
            block(729+86*i,163,80,46,'Tile '+str(i+1),'secondary')
    panel(6,274,'c    Graph   /   Decide what to fuse')
    block(8,334,110,59,'S = QKᵀ','neutral')
    block(148,334,187,59,'P = softmax(S)','neutral')
    block(365,334,105,59,'O = PV','neutral')
    for x in [119,336]:p.text(x,362,28,'→',23,bold=True)
    p.text(3,413,465,'or',18,'muted')
    block(8,434,462,59,'One kernel with an online reduction')
    panel(527,274,'d    Engine   /   Rebatch each step')
    for i,t in enumerate(['Step t','Step t + 1']):
        x=550+i*248
        p.text(x,344,170,t,20,'muted',bold=True)
        for j,req in enumerate(['A','B'] if i==0 else ['B','C']):
            block(x,376+j*62,170,50,'Request '+req,{'A':'neutral','B':'accent','C':'secondary'}[req])
    p.text(719,432,80,'→',23,bold=True)
    p.save()


def coverage():
    p=Plate('coverage','Timing and named targets','Most papers time isolated kernels. Device and language mentions overlap.',354,['accent','secondary'])
    p.head(5,493,'a    Timing endpoint by scope')
    p.head(521,471,'b    Targets named in 160 reports')
    data=read('results/endpoints')
    xs=(163,251,342,438)
    for x,lab in zip(xs,['None','Local','App.','Service']):
        p.text(x-43,77,86,lab,18,'muted',bold=True)
    for i,a in enumerate(data):
        y=126+i*60
        p.text(6,y,111,a['scope'].title(),20,align='left',bold=True)
        for x,k in zip(xs,['none','local','model','service']):
            z=int(a[k])
            p.rect(x-42,y-28,84,56,'accent' if z else 'neutral',round(9+32*z/int(a['n'])) if z else 5)
            p.text(x-42,y,84,z,22,'ink' if z else 'muted',bold=bool(z))
    counts=read('results/target_counts')
    for x,axis,title,color in [(520,'platform','Platform','accent'),(765,'language','Language / IR','secondary')]:
        p.text(x,70,218,title,19,'muted','left',True)
        for i,r in enumerate(t for t in counts if t['axis']==axis):
            y=101+i*29
            n=int(r['reports'])
            p.text(x,y,93,r['tag'],18,'ink','left')
            p.rect(x+91,y-6,92,12,'neutral',10)
            p.rect(x+91,y-6,92*n/120,12,color)
            p.text(x+183,y,41,n,18,'ink','right',True)
    p.save()

def baseline():
    p=Plate('baseline','Comparator sensitivity','Two methods exchange places under the compiled reference. The count of reversals depends on the margin.',373,['accent','secondary'])
    p.head(6,420,'a    Level 2 faster rate (%)')
    p.head(460,533,'b    Reversals by minimum gap (pp)')
    for q in [70,80,90,100]:
        y=57+7*(100-q)+16
        p.line(143,y,365,y)
    b=read('results/bounds')
    for i,r in enumerate(b):
        col=['accent','secondary'][i]
        e,c=map(int,[r['eager'],r['compiled']]); y=73+7*(100-e);Y=73+7*(100-c)
        p.line(144,y,365,Y,col,4)
        for x,yy,val in [(144,y,e),(365,Y,c)]:
            if i:p.rect(x-7,yy-7,14,14,col)
            else:p.cell(x-8,yy-8,16,16,f"ellipse;fillColor={colors[col]};strokeColor=none;")
            p.text(94 if x==144 else 377,yy,42,val,22,col,bold=True)
        p.text(5,y,90,['Opus','Gemini'][i],20,col,'left',True)
    for x,t in [(144,'Eager'),(365,'Compiled')]:p.text(x-62,331,124,t,20,bold=True)
    for x,t in zip([514,682,779,866,956],['Study','Pairs','> 0','> 1','> 2']):
        p.text(463 if x==514 else x-36,70,145 if x==514 else 72,t,19,'muted','left' if x==514 else 'center',True)
    rows=read('results/sensitivity')
    entries=[]
    for j,study in enumerate(['KernelBench','DRTriton','CUDA Agent','Dr. Kernel','MusaCoder']):
        sub=rows[3*j:3*j+3]
        entries.append((study,[int(sub[0]['comparisons'])]+[int(z['reversed']) for z in sub]))
    entries.append(('All pairs',list(map(sum,zip(*(x for _,x in entries))))))
    p.line(460,304,992,304,'ink')
    for i,(study,vals) in enumerate(entries):
        y=110+i*42+(10 if i==5 else 0)
        p.text(463,y,170,study,19,'ink','left',i==5)
        for j,(x,val) in enumerate(zip([682,779,866,956],vals)):
            if j>0 and i<5:p.rect(x-41,y-19,82,38,'accent',round(5+100*val/vals[0]))
            p.text(x-39,y,78,val,21,'ink',bold=i==5)
    p.save()

def feedback():
    p=Plate('feedback','Feedback under a ten-call budget','Profiling lowers the win rate in three of nine matched cells.',320,['success','danger'])
    p.head(6,467,'a    Reported win rates (%)')
    p.head(509,483,'b    Change from adding profiles (pp)')
    for x,t in zip([55,265,350,435],['Model','L1','L2','L3']):
        p.text(9 if x==55 else x-40,69,176 if x==55 else 80,t,18,'muted','left' if x==55 else 'center',True)
    for i,x in enumerate([591,753,915]):
        p.text(x-75,69,150,'L'+str(i+1),18,'muted',bold=True)
        p.line(x,88,x,272,'neutral')
    for i,r in enumerate(read('data/feedback')):
        a,b=int(r['history_execution_pct']),int(r['history_execution_profiler_pct'])
        j,k=divmod(i,3); y=115+j*62
        if k==0:
            p.text(9,y,198,r['model'],20,'ink','left',True)
            if j<2:p.line(8,y+31,473,y+31)
        p.text(221+85*k,y,84,f'{a} → {b}',19)
        x=591+k*162
        n=b-a; c='success' if n>0 else 'danger'
        p.rect(min(x,x+5*n),y-9,abs(5*n),18,c)
        p.text(x+5*n+(3 if n>0 else -37),y,34,f'{n:+d}'.replace('-','−'),18,c,'left' if n>0 else 'right',True)
    p.text(9,296,460,'Execution → execution with profiles',18,'muted','left')
    p.text(508,296,480,'Left of zero indicates fewer wins',18,'muted')
    p.save()

def serving():
    p=Plate('serving','Serving response','A negative change at batch cap 32 and length 64 breaks uniform improvement.',316,['success','danger'])
    p.head(6,986,'Latency reduction (%)')
    p.text(371,21,617,'Input length = output length (tokens)',19,'muted','right')
    p.text(10,73,164,'Batch cap',20,'muted','left',True)
    for j,r in enumerate(read('results/paired_latency')):
        i,k=divmod(j,6); x=211+141*k;y=119+54*i
        if not i:p.text(x-68,73,136,f"{int(r['length']):,}",20,'muted',bold=True)
        if not k:p.text(12,y,103,r['batch'],21,'ink','right',True)
        n=float(r['reduction_pct'])
        p.rect(x-68,y-25,136,50,'success' if n>=0 else 'danger',round(6+26*abs(n)) if n>=0 else 28)
        p.text(x-67,y,134,f'{n:+.3f}'.replace('-','−'),21,bold=n<0 or n>1)
    p.save()

def contexts():
    p=Plate('contexts','Context weights','A shift in long-context weight can reverse the lead. Five primary pairs can change places under general reweighting.',630,['accent','secondary'])
    p.head(6,445,'a    Time saved by Fable (µs)')
    p.head(486,506,'b    Fable advantage (100 × log ratio)')
    p.text(6,78,122,'Tokens',19,'muted',bold=True)
    p.text(135,78,140,'Astra faster',19,'secondary',bold=True)
    p.text(289,78,160,'Fable faster',19,'accent',bold=True)
    p.line(280,99,280,310,'neutral')
    u=read('data/ultrafast')
    f,a=[next(z for z in u if z['series']=='agents' and z['model']==m) for m in ['Fable 5.2','GPT-6.3 Astra']]
    d=[]
    for i,t in enumerate([1242,8192,32768,131072]):
        y=127+i*53
        p.text(8,y,111,f'{t:,}',21,'ink','right')
        v=[float(x['ms'+str(t)]) for x in [f,a]]
        d.append(math.log(v[1]/v[0]))
        delta=(v[1]-v[0])*1000
        x=280+6.5*delta
        tone='accent' if delta>0 else 'secondary'
        p.rect(min(x,280),y-10,abs(x-280),20,tone)
        p.text(x+3 if delta>0 else x-66,y,63,f'{delta:+.1f}'.replace('-','−'),19,tone,bold=True)
    p.line(6,206,450,206)
    s,l=50*sum(d[:2]),50*sum(d[2:]);z=s/(s-l)
    def X(w):return 555+w*417
    def Y(v):return 165-248*v
    for t in [.4,0,-.4]:
        p.line(X(0),Y(t),X(1),Y(t),'neutral' if not t else 'stroke')
        p.text(485,Y(t),59,'0' if not t else f'{t:+.1f}'.replace('-','−'),18,'muted','right')
    for t in [0,.25,.5,.75,1]:
        p.text(X(t)-26,284,52,f'{t:g}',18,'muted')
    for j in range(11):p.rect(X(.5)-1,66+j*18,2,10,'muted')
    for start,end,col in [(0,z,'secondary'),(z,1,'accent')]:
        p.line(X(start),Y(s+(l-s)*start),X(end),Y(s+(l-s)*end),col,4)
    p.cell(X(z)-7,158,14,14,"ellipse;fillColor="+colors['ink']+";strokeColor=none;")
    p.text(558,101,180,'Tie at 0.486',20,'ink',bold=True)
    p.line(694,117,X(z)-5,159,'ink',2)
    p.text(541,319,447,'Weight on the two long contexts',19,'ink',bold=True)
    p.rect(7,381,986,2,'ink')
    p.text(7,358,980,'c    Smallest share of weight that must move to tie (%)',23,'ink','left',True)
    records=sorted([r for r in read('results/context_mixture') if r['selection']=='primary' and r['min_tv']],key=lambda r:float(r['min_tv']))
    for t in range(0,51,10):
        x=397+t*10
        p.line(x,421,x,618,'stroke' if t else 'neutral')
        p.text(x-25,402,50,t,18,'muted')
    for j,r in enumerate(records):
        y=442+39*j
        p.text(10,y,362,r['first']+'  /  '+r['second'],20,'ink','left',j==0)
        tv=100*float(r['min_tv'])
        p.rect(397,y-8,10*tv,16,'accent' if not j else 'neutral')
        p.text(406+10*tv,y,70,f'{tv:.2f}',19,'ink','left',True)
    p.save()

def atlas():
    """Every fully mapped report has one number in both sizes."""
    records=read('results/atlas')
    periods=['2023–24','2025 H1','2025 H2','2026 Q1','2026 Q2','2026 Q3','2026 Q4']
    lanes=[('knob','Knobs','accent'),('fixed','Kernel · fixed','accent'),('learned','Kernel · trained','accent'),
           ('graph','Graph','accent'),('engine','Engine','accent'),('bench','Benchmark','secondary'),
           ('verify','Verification','warning'),('analysis','Analysis','warning'),('support','Tools','neutral'),('context','Context','neutral')]
    def lane(r):
        return r['lane']
    def period(r):
        d=r['date']
        if len(d)==4:return 7
        if d[:4]<'2025':return 0
        if d[:4]=='2025':return 1+int(d[5:7]>'06')
        return 3+(int(d[5:7])-1)//3
    def sub(k,i):
        return [r for r in records if lane(r)==k and period(r)==i]
    lookup={r['id']:r['number'] for r in records}
    assert [r['id'] for r in records if period(r)==7]==['R073']
    for poster in (False,True):
        cols=[1,1,3,2,2,2,3] if poster else [2,2,4,3,4,4,4]
        unit=229 if poster else 36
        space=14 if poster else 4
        x0=263 if poster else 144
        dy=37 if poster else 27
        y0=219 if poster else 76
        def laneh(k):
            return max(math.ceil(len(sub(k,j))/n) for j,n in enumerate(cols))*dy+(13 if poster else 7)
        heights=[laneh(k) for k,_,_ in lanes]
        width= x0+sum(cols)*unit+len(cols)*space+14 if poster else 1000
        bottom=y0+sum(heights)
        height=bottom+(192 if poster else 51)
        name='panorama' if poster else 'atlas'
        p=Plate(name,'Development of LLM kernel research','Each numbered entry denotes one manuscript. The columns use submission dates, and rows distinguish optimization scope and research role.',height,['accent','secondary','warning'])
        if poster:
            p.xml.find('.//mxGraphModel').set('pageWidth',str(width))
            p.root.find(".//mxCell[@id='canvas-bounds']/mxGeometry").set('width',str(width))
            p.xml.set('data-width-mm','700')
            p.text(20,44,width-40,'LLM kernel research    /    '+str(len(records))+' mapped manuscripts',23,'ink','left',True).set('style',
                'text;html=0;strokeColor=none;fillColor=none;fontFamily=Arial;fontColor='+colors['ink']+';fontSize=42;fontStyle=1;align=left;verticalAlign=middle;spacing=0;whiteSpace=nowrap;')
            p.text(20,97,width-40,'Read across for time and down for the decision an optimizer controls. Each numbered title links to its source. The companion index gives the full title and evidence record.',23,'muted','left')
            for j,(c,text) in enumerate([('accent','Optimizers'),('secondary','Benchmarks'),('warning','Verification and analysis'),('neutral','Tools and context')]):
                x=width-1500+365*j
                p.rect(x,33,19,19,c)
                p.text(x+34,43,330,text,23,'ink','left',True)
            p.line(15,133,width-15,133,'ink',3)
        else:
            p.head(4,991,'Research role and report date')
            p.text(389,21,600,'Selected links     006 → 138 → 171       235 → 246',20,'ink','right',True)
        x=x0
        for j,n in enumerate(cols):
            w=n*unit+space
            cnt=sum(period(r)==j for r in records)
            label=periods[j]+('    /    '+str(cnt) if poster else '')
            p.text(x,y0-(42 if poster else 15),w,label,23 if poster else 18,'ink',bold=True)
            p.line(x,y0,x,bottom,'stroke',1.5 if poster else 1)
            x+=w
        p.text(16 if poster else 5,y0-(42 if poster else 15),x0-20,'Scope or role' if poster else 'Group',23 if poster else 18,'ink','left',True)
        def item(r,x,y,c):
            if poster:
                p.rect(x+3,y+2,unit-7,dy-4,c,22 if r['id'] in ('R119','R128','S0504','R003','R001') else 9)
                p.text(x+8,y+dy/2,35,r['number'],18,c,'left',True)
                el=p.text(x+47,y+dy/2,unit-50,r['short'],18,'ink','left',False)
                if len(r['short'])>=17:el.set('style',el.get('style').replace('fontSize=18','fontSize=14' if len(r['short'])>=21 or r['id']=='S0484' else 'fontSize=16'))
                p.root.remove(el)
                link=ET.SubElement(p.root,'object',id='entry-'+r['id'],label=el.attrib.pop('value'),link=r['link'],
                    tooltip=r['id']+'  /  '+r['date']+'  /  '+r['title'])
                el.attrib.pop('id');link.append(el)
            else:
                keypaper=r['id'] in ('R119','R128','S0504','R003','R001')
                p.rect(x+1,y+1,unit-2,dy-2,c,31 if keypaper else 10)
                el=p.text(x,y+dy/2,unit,r['number'],18,'ink',bold=keypaper,key='entry-'+r['id'])
        y=y0
        for (k,title,c),h in zip(lanes,heights):
            p.line(4,y,width-6,y,'ink' if k in ('knob','bench','verify','support') else 'stroke',1.5)
            p.rect(5,y+4,6 if poster else 4,h-8,c)
            p.text(21 if poster else 13,y+h/2,x0-14,title,23 if poster else 18,c,'left',True if poster else False)
            if poster:p.text(x0-48,y+h/2,36,sum(lane(r)==k for r in records),18,'muted','right')
            x=x0
            for j,n in enumerate(cols):
                values=sub(k,j)
                for a,r in enumerate(values):
                    item(r,x+space/2+a%n*unit,y+(h-dy*math.ceil(len(values)/n))/2+(a//n)*dy,c)
                x+=n*unit+space
            y+=h
        p.line(4,bottom,width-5,bottom,'ink',2)
        item(next(r for r in records if period(r)==7),6,bottom+9,'accent')
        if poster:
            p.text(253,bottom+27,2500,'2026 proceedings, quarter unknown   /   Kernel · trained. Other dates use arXiv submission or Crossref issue metadata. The last quarter ends on 16 December.',20,'muted','left')
            for j,(heading,path,explain) in enumerate([
                ('Benchmark revision',['R119','R128'],'The revision examines what the original evaluation actually executes.'),
                ('Test sensitivity',['R128','S0504'],'Mutation witnesses separate additional tests from changes in tolerance.'),
                ('Serving infrastructure',['R003','R001'],'FleetRSI reuses the hot-update mechanism of RSInfer.')]):
                x=15+j*(width-30)/3
                p.line(x,bottom+66,x+(width-80)/3,bottom+66,'stroke',2)
                p.text(x,bottom+92,1050,heading,23,'muted','left',True)
                title='    →    '.join(lookup[i]+'  '+next(r['short'] for r in records if r['id']==i) for i in path)
                p.text(x,bottom+129,1050,title,23,'ink','left',True)
                p.text(x,bottom+164,1060,explain,20,'ink','left')
        else:
            p.text(56,bottom+23,930,'Kernel · trained, 2026 (quarter unknown)        Numbers refer to the supplementary index.',18,'muted','left')
        p.save()


def update_affiliations():
    """Refresh the institutional labels without changing the editable geometry."""
    path=src/'lineage.drawio'
    doc=ET.parse(path).getroot()
    labels={x.get('id'):x for x in doc.iter('mxCell') if x.get('id','').startswith('affiliation-')}
    titles={x.get('report'):x for x in doc.iter('object') if x.get('report')}
    reports={x['id']:x for x in read('data/matrix')}
    with (base/'data/affiliations.tsv').open(encoding='utf-8') as f:
        for a in csv.DictReader(f,delimiter='\t'):
            k=a['id']
            labels['affiliation-'+k].set('value',a['label'])
            r=reports[k]
            titles[k].set('tooltip','  /  '.join((r['title'],r['date'],a['affiliations'])))
            titles[k].set('link',r['read_url'])
    write(doc,path)

def combine():
    doc=ET.Element('mxfile',host='app.diagrams.net',type='device')
    for n,name in enumerate(names,1):
        page=ET.parse(src/(name+'.drawio')).find('diagram')
        page.set('name',f'{n}  {name.title()}')
        doc.append(page)
    write(doc,base/'figures.drawio')

def export(binary,selected):
    from pypdf import PdfReader,PdfWriter
    with tempfile.TemporaryDirectory() as tmp:
        for name in selected:
            target=Path(tmp)/(name+'.pdf')
            subprocess.run([binary,'--export','--format','pdf','--crop','--border','0','--output',str(target),str(src/(name+'.drawio'))],check=True,timeout=90)
            pdf=PdfReader(target)
            assert len(pdf.pages)==1
            file=PdfWriter()
            file.pdf_header="%PDF-1.5"
            original=pdf.pages[0]
            scale=(162*72/25.4)/float(original.mediabox.width)
            page=file.add_blank_page(width=162*72/25.4,height=scale*float(original.mediabox.height))
            page.merge_scaled_page(original,scale)
            file.write(out/(name+'.pdf'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--charts',action='store_true')
    parser.add_argument('--drawio',help='Path to draw.io Desktop executable for PDF export')
    parser.add_argument('--only',choices=names+['atlas'],nargs='+',help='Select PDF exports')
    args=parser.parse_args()
    if args.charts:
        update_affiliations()
        for render in [atlas,scopes,coverage,baseline,feedback,serving,contexts]:render()
    combine()
    if args.drawio:export(args.drawio,args.only or names+['atlas'])
