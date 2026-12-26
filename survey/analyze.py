"""Rebuild the manuscript's descriptive analyses from the deposited CSV files."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
from statistics import mean,median,geometric_mean as gm
import csv,math,json
from decimal import Decimal
import numpy as np
base=Path(__file__).resolve().parent
D,R,F=[base/d for d in ('data','results','figures')]
for p in [R,F]:p.mkdir(exist_ok=True)
def read(n):
    with (D/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(n,cols,rows):
    with (R/(n+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
def tex(n,rows):
    (R/(n+'.tex')).write_text('\n'.join(rows)+'\n')
def row(*items):return ' & '.join(map(str,items))+r' \\'
m=read('matrix');o=[e for e in m if e['population']=='optimizer']
assert len({e['id'] for e in m})==len(m)
assert all((e['population']=='optimizer')==(e['kind']=='opt' and e['depth']=='sections') for e in m)
stats={'placements':sum(len(e['list_lines'].split(';')) for e in m if e['list_lines']),'collection_urls':sum(e['origin']=='collection' for e in m),
       'population':dict(Counter(e['population'] for e in m)),
       'roles':dict(Counter(e['kind'] for e in m if e['depth']=='sections'))}
def bits(x):
    b,d,h=(int(x[k]=='Y') for k in ['strong','multi','holdout'])
    return [b,d,h,int(x['endpoint'] in ['model','service']),int(x['endpoint']=='service'),int(x['replay']=='Y'),b*d*h]
strata=[('All',o)]
for key,names in [('scope',dict(knob='Knobs',kernel='Kernel',graph='Graph',engine='Engine')),
                  ('learning',dict(frozen='Fixed LM',fit='Fitted',rl='Policy')),
                  ('endpoint',dict(none='No timing',local='Local',model='Application',service='Service'))]:
    for value,name in names.items():strata.append((name,[e for e in o if e[key]==value]))
counts=[[name,len(g),*map(sum,zip(*map(bits,g)))] for name,g in strata]
save('strata','group n comparator device holdout integrated service replay BDH',counts)
tex('strata',[('\\midrule\n' if i in [1,5,8] else '')+row(*v) for i,v in enumerate(counts)])
membership=defaultdict(list)
for e in o:membership[''.join(map(str,bits(e)[:3]))].append(e['id'])
save('overlap','BDH count ids',[(k,len(v),' '.join(v)) for k,v in sorted(membership.items())])
with (D/'holdout.tsv').open() as fh:
    hc={r['id']:r['H_recode'] for r in csv.DictReader(fh,delimiter='\t')}
stats['H_review']=dict(Counter(e['holdout']+'_'+hc[e['id']] for e in o if e['id'] in hc))
with (D/'witness.tsv').open() as fh:
    joined=list(csv.DictReader(fh,delimiter='\t'))
roles={r['id']:r['kind'] for r in m}
assert sorted(r['id'] for r in joined if roles[r['id']]=='opt')==sorted(membership['111'])
assert len({r['id'] for r in joined})==len(joined)
verdicts={'Yes':'confirmed','Conditional':'conditional','Unconfirmed':'unconfirmed'}
decisions=Counter((roles[r['id']],verdicts[r['same_workload_two_target_join']]) for r in joined)
stats['joined_sensitivity']={'eligible':len(membership['111']),
    **{v:decisions['opt',v] for v in verdicts.values()}}
stats['benchmark_controls']={v:decisions['bench',v] for v in verdicts.values()}
integrated={e['id'] for e in o if e['scope']=='kernel' and bits(e)[3]}
stats['kernel_integrated_and_BDH']=sorted(integrated.intersection(membership['111']))
print('H review',stats['H_review'])
breadth=[]
for scope in ['knob','kernel','graph','engine']:
    sub=[e for e in o if e['scope']==scope]
    rates=[sum(x['endpoint']==k for x in sub) for k in ['none','local','model','service']]
    breadth.append([scope,len(sub),*rates])
save('endpoints','scope n none local model service',breadth)
mix=[]
for scope in ['kernel','graph','engine','knob']:
    line=[scope]
    for fixed in [True,False]:
        cohort=[e for e in o if e['scope']==scope and (e['learning']=='frozen')==fixed]
        line.extend([len(cohort),sum(bits(e)[3] for e in cohort)])
    mix.append(line)
save('scope_mix','scope fixed_n fixed_integrated updated_n updated_integrated',mix)
for w,name in [(lambda a,b:a+b,'overlap'),(lambda a,b:b,'updated_mix')]:
    sub=[(w(a,b),c/a,d/b) for _,a,c,b,d in mix if a*b]
    stats[name]=[sum(z[0]*z[i] for z in sub)/sum(z[0] for z in sub) for i in (1,2)]
a=read('comparators');matrix=np.array([[round(float(e['compiled'+j])-float(e['eager'+j]),3) for j in '123'] for e in a])
save('comparator_delta','id policy L1_pp L2_pp L3_pp',[(e['source'],e['policy'],*v) for e,v in zip(a,matrix)])
stats['kb_median_pp']=np.median(matrix[:7],axis=0).tolist()
studies=list(dict.fromkeys(e['source'] for e in a))
with (D/'ranking_screen.tsv').open() as fh:
    screen=list(csv.DictReader(fh,delimiter='\t'))
assert sorted(z['id'] for z in screen)==sorted(e['id'] for e in o if e['learning']=='rl')
assert studies==['R119']+[z['id'] for z in screen if z['eligible']=='yes']
pairs=[];summary=[];leaders=[];selection=[]
study_names={'R119':'KernelBench','R064':'DRTriton','R066':'CUDA Agent','R067':'Dr.~Kernel','R078':'MusaCoder (CUDA)'}
for src in studies:
    sub=[e for e in a if e['source']==src]
    for lev in '123':
        keys=['eager'+lev,'compiled'+lev]
        maxima=[max(Decimal(t[k]) for t in sub) for k in keys]
        winners=[[e for e in sub if Decimal(e[k])==peak] for k,peak in zip(keys,maxima)]
        tops=[' | '.join(e['policy'] for e in group) for group in winners]
        scores=sorted({Decimal(e[keys[1]]) for e in winners[0]})
        low,high=maxima[1]-scores[-1],maxima[1]-scores[0]
        min_gap=None
        if len(set(tops))==2 and all(' | ' not in t for t in tops):
            best=[next(t for t in sub if t['policy']==pol) for pol in tops]
            min_gap=min(abs(Decimal(best[0][k])-Decimal(best[1][k])) for k in keys)
        leaders.append([src,lev,*tops,int(tops[0]!=tops[1]),min_gap,low,high])
        if high:
            loss=' or '.join(f'{maxima[1]-s:.1f}' for s in reversed(scores))
            selection.append(row(study_names[src],lev,' or '.join(f'{s:.1f}' for s in reversed(scores)),
                                 f'{maxima[1]:.1f}',loss))
        for i,j in combinations(sub,2):
            de,dc=[Decimal(i[k])-Decimal(j[k]) for k in keys]
            status=['unresolved' if min(abs(de),abs(dc))<=margin else ('reverse' if de*dc<0 else 'stable') for margin in [0,1,2]]
            pairs.append([src,lev,i['policy'],j['policy'],int(i['scale']==j['scale']),de,dc,*status])
    for k,margin in enumerate([0,1,2]):
        z=Counter(x[7+k] for x in pairs if x[0]==src)
        summary.append([src,margin,len(sub),sum(z.values()),z['reverse'],z['stable'],z['unresolved']])
save('ordering','source level first second same_scale eager_pp compiled_pp margin0 margin1 margin2',pairs)
save('sensitivity','source margin policies comparisons reversed stable unresolved',summary)
save('leaders','source level eager compiled changed unique_swap_min_gap_pp min_loss_pp max_loss_pp',leaders)
tex('selection',selection)
stats['ranking']={'leader_set_changes':sum(z[4] for z in leaders),
    'loss_counts':{'always_zero':sum(z[7]==0 for z in leaders),
                   'tie_dependent':sum(z[6]==0<z[7] for z in leaders),
                   'always_positive':sum(z[6]>0 for z in leaders),
                   'always_over_2':sum(z[6]>2 for z in leaders)},
    'unique_replacements':sum(z[5] is not None for z in leaders),
    'unique_replacements_over_2':sum(z[5] is not None and z[5]>2 for z in leaders)}
for k,margin in enumerate([0,1,2]):
    rows=[r for r in summary if r[1]==margin]
    stats['ranking'][margin]=dict(counts=dict(Counter(r[7+k] for r in pairs)),
        by_level=[dict(Counter(r[7+k] for r in pairs if r[1]==l)) for l in '123'],
        mean_study=mean(r[4]/r[3] for r in rows),
        omit={src:dict(Counter(r[7+k] for r in pairs if r[0]!=src)) for src in studies},
        same_scale=dict(Counter(r[7+k] for r in pairs if r[4])))
bounds=[]
for r in read('level2'):
    hit,=[x for x in a if x['source']==r['source'] and x['policy']==r['policy']]
    assert int(r['n'])==100
    q,e,c=int(r['passes']),int(hit['eager2']),int(hit['compiled2'])
    lo,hi=max(0,e+c-q),min(e,c)
    assert lo<=hi
    bounds.append([r['policy'],q,e,c,lo,hi,e-hi,e-lo,c-hi,c-lo])
save('bounds','policy pass eager compiled both_min both_max eager_only_min eager_only_max compiled_only_min compiled_only_max',bounds)
f=read('feedback');s=read('sglang')
G=np.array([[float(e[k]) for k in ('history_pct','history_execution_pct','history_execution_profiler_pct')] for e in f])
v=G[:,2]-G[:,1]
stats['feedback']={'profile_delta':v.tolist(),'median':median(v),'positive':int(sum(v>0)),
                   'execution_delta':(G[:,1]-G[:,0]).tolist(),'profile_vs_independent':[float(r[2])-float(e['independent_10_pct']) for r,e in zip(G,f) if e['independent_10_pct']]}
T=np.array([float(e['baseline_ms']) for e in s]);U=np.array([float(e['pr_ms']) for e in s]);z=100*(T-U)/T
stats['sglang']={'positive':int(sum(z>0)),'median_pct':median(z),'time_weighted_pct':100*(1-U.sum()/T.sum()),'min_pct':min(z),'max_pct':max(z)}
save('paired_latency','batch length delta_ms reduction_pct',[(e['max_batch_size'],e['input_len'],diff,val) for e,diff,val in zip(s,T-U,z)])
stats['sglang']['by_length']={j:100*(1-U[g].sum()/T[g].sum()) for j,g in
    [(j,[e['input_len']==j for e in s]) for j in dict.fromkeys(e['input_len'] for e in s)]}
u=read('ultrafast')
def ms(e):return [float(e['ms'+c]) for c in ('1242','8192','32768','131072')]
starter=ms(u[0]);agents=[e for e in u if e['series']=='agents']
pool=[e for e in u if e['series'] in ['agents','effortRuns'] and e['status'] in ['pass','recheck']]
def ratio(e):return gm(b/t for b,t in zip(starter,ms(e)))
def tps(e):return mean(3500/t for t in ms(e))
def pair(e):return e['model'],e['harness']
def board(e):return max([r for r in pool if pair(r)==pair(e)],key=ratio)
discrepancy=max(abs(ratio(e)-float(e['speedup'])) for e in pool)
assert discrepancy<1e-6,discrepancy
stats['ultrafast']={'n_rows':len(pool),'n_primary':len(agents),'changed':[e['model'] for e in agents if e!=board(e)],
 'primary_median':median(map(ratio,agents)),'board_median':median(map(ratio,map(board,agents))),
 'max_abs_difference':discrepancy,'variants_median':median(int(e['variants']) for e in agents),
 'range':[min(map(ratio,agents)),max(map(ratio,agents))]}
save('public_scores','model harness effort geomean equivalent_tps primary display note',
     [[*pair(e),e['effort'],ratio(e),tps(e),int(e in agents),int(e==board(e)),e['note']] for e in pool])
def first_over_second_log_speed_ratios(first,second):
    return [math.log(y/x) for x,y in zip(ms(first),ms(second))]

def minimum_mass_to_tie(gaps):
    w=[1/len(gaps)]*len(gaps)
    if min(gaps)>0 or max(gaps)<0:
        return None, []
    d=gaps if mean(gaps)>=0 else [-v for v in gaps]
    deficit=mean(d)
    dest=d.index(min(d))
    for origin in sorted(range(len(d)),key=d.__getitem__,reverse=True):
        gain=d[origin]-d[dest]
        if deficit<=0 or gain==0:
            break
        moved=min(deficit/gain,w[origin])
        w[origin]-=moved
        w[dest]+=moved
        deficit-=moved*gain
    assert abs(sum(a*b for a,b in zip(d,w)))<1e-12
    return sum(abs(v-1/len(d)) for v in w)/2,w

cross=[]; free=[]; robust=[]
for mode,records in [('primary',agents),('display',list(map(board,agents)))]:
    for x,y in combinations(records,2):
        ds=first_over_second_log_speed_ratios(x,y)
        a1,b1=mean(ds[:2]),mean(ds[2:])
        if a1*b1<0:cross.append([mode,x['model'],y['model'],a1,b1,a1/(a1-b1)])
        tv,w=minimum_mass_to_tie(ds)
        free.append([mode,x['model'],y['model'],*ds,tv,*(w or [None]*len(ds))])
        gap=mean(ds)
        robust.append([mode,x['model'],y['model'],gap,100*math.tanh(abs(gap)/2)])
    stats['ultrafast'][mode+'_ambiguous']={str(t):sum(z[0]==mode and z[-1]<=t for z in robust) for t in [.01,.1,.5,1]}
    stats['ultrafast'][mode+'_unrestricted_crossovers']=sum(z[0]==mode and min(z[3:7])<0<max(z[3:7]) for z in free)
save('crossovers','selection first second short_log_ratio long_log_ratio long_weight',cross)
save('context_mixture','selection first second log1242 log8192 log32768 log131072 min_tv weight1242 weight8192 weight32768 weight131072',free)
save('perturbation','selection first second log_ratio tie_radius_pct',robust)
g,f=[next(t for t in agents if t['model']==name) for name in ['GPT-6.3 Astra','Fable 5.2']]
p=read('protocol');rat=[float(e['geomean_speedup']) for e in p]
stats["ultrafast"].update(
    crossing_primary=sum(e[0]=="primary" for e in cross),crossing_display=sum(e[0]=="display" for e in cross),
    fable_advantage_pct=100*(ratio(f)/ratio(g)-1),tps_advantage_pct=100*(tps(f)/tps(g)-1),
    variant_range=[min(int(t["variants"]) for t in agents),max(int(t["variants"]) for t in agents)])
stats['protocol_sequential_pct']=[100*(1-b/a) for a,b in zip(rat,rat[1:])]
stats['contrast_deltas']=[(e['source'],e['measure'],round(float(e['second'])-float(e['first']),9)) for e in read('contrasts') if e['source'] not in ('R062','R094')]
labels=['Starter','Fable 5.2','GPT-6.3 Astra*','Opus 5.5','Kimi K3.1 Pro']
ts=[u[0]]+[next(t for t in agents if t['model']==k.rstrip('*')) for k in labels[1:]]
tex('tiers',[row(l,*[f'{v:.4f}' for v in ms(e)],f'{ratio(e):.6f}',f'{tps(e):.2f}') for l,e in zip(labels,ts)])
def tsv(file):
    with (D/(file+'.tsv')).open() as fh:return list(csv.DictReader(fh,delimiter='\t'))
seed={r['id']:r for r in o if r['origin']=='collection'}
original={k:dict(v) for k,v in seed.items()}
for z in tsv('recode_differences'):
    original[z['id']][z['field']]=z['original']
def agreement(data):
    left,right=map(Counter,zip(*data))
    p=sum(x==y for x,y in data)/len(data)
    q=sum(left[k]*right[k] for k in left)/len(data)**2
    return [len(data),sum(x==y for x,y in data),round(p,5),round(q,5),round((p-q)/(1-q),5) if q!=1 else None]
agreements=[]
for k in ('scope','learning','endpoint','multi','strong'):
    pairs=[(original[r['id']][k],r[k]) for r in tsv('recode_independent')]
    agreements.append([k,*agreement(pairs)])
save('recoding','field n exact observed expected kappa',agreements)
expanded=[r for r in o if r['origin']=='search']
conservative=[dict(r,holdout='NR') if r['id'] in {'R077','R092','R100','S0465'} else r for r in o]
cohorts=[('Original coding',list(original.values())),('Revised collection',list(seed.values())),('New reports',expanded),('Combined',o),
         ('Timed only',[r for r in o if r['endpoint']!='none']),('ML endpoints only',[dict(r,endpoint='local') if r['id'] in {'S0410','S0442','S0460','S0465','S0544'} else r for r in o]),
         ('Conservative H',conservative),
         ('Conservative H without proxy validation',[dict(r,holdout='NR') if r['id']=='R002' else r for r in conservative]),
         ('Excluding DPO',[r for r in o if r['id']!='R080']),('No score-only second device',[dict(r,multi='NR') if r['id']=='S0382' else r for r in o])]
changes=[]
for title,g in cohorts:
    k=[r for r in g if r['scope']=='kernel']
    changes.append([title,len(g),*map(sum,zip(*map(bits,g))),len(k),sum(bits(r)[3] for r in k),sum(bits(r)[0]*bits(r)[1] for r in g)])
save('expansion','cohort n B D H I S R BDH kernel kernel_I BD',changes)
tex('expansion',[row(*z[:9]) for z in changes[:4]])
hits=tsv('retrieval')
flow=Counter(z['decision'] for z in hits)
assert {r['linked_id'] for r in hits if r['decision']=='included'}=={z['id'] for z in m if z['origin']=='search'}
save('screening','decision n',sorted(flow.items()))
save('unretrieved','id source title url',[
    [h['linked_id'],h['query'].rstrip('0123456789'),h['title'],h['url']]
    for h in hits if h['decision']=='unretrieved'])
sources=['arXiv','HF','Crossref','OpenReview']
matched=defaultdict(set)
for z in hits:
    if z['linked_id']: matched[z['linked_id']].add(next(s for s in sources if z['query'].startswith(s)))
source_rows=[]
for label in sources:
    source_rows.append([label,sum(z['query'].startswith(label) for z in hits),*[sum(label in matched[r['id']] and r['depth']=='sections' and r['origin']==o for r in m) for o in ['collection','search']],sum(matched[r['id']]=={label} and r['origin']=='search' for r in m)])
save('sources','source hits collection added exclusive_added',source_rows)
gap=[]
for gpu in ['A100','H100']:
    pair={z['harness']:z for z in tsv('hardware') if z['gpu']==gpu}
    gap.append([gpu,*[int(pair['Codex'][k])-int(pair['Claude Code'][k]) for k in ('correct_pct','pass_pct')]])
save('device_gap','gpu correct_pp pass_pp',gap+[['H100_minus_A100',*[y-x for x,y in zip(gap[0][1:],gap[1][1:])]]])
stats['screen']=flow

(R/'summary.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')

tex('sources',[row('Hugging Face Papers' if z[0]=='HF' else z[0],*z[1:]) for z in source_rows])
hardware=tsv('hardware')
tex('hardware',[row(model+' / '+next(x['harness'] for x in hardware if x['model']==model),*[z[k] for z in hardware if z['model']==model for k in ('correct_pct','pass_pct')]) for model in dict.fromkeys(z['model'] for z in hardware)]+[row('GPT minus Claude (pp)',*gap[0][1:],*gap[1][1:])])

def lane(r):
    if r['kind']!='opt':return r['kind']
    if r['scope']=='kernel':return 'fixed' if r['learning']=='frozen' else 'learned'
    return r['scope']
reports=sorted((r for r in m if r['depth']=='sections'),key=lambda r:(r['date'].ljust(10,'9'),r['id']))
def index_row(i,z):
    # Only optimizer studies contribute to the cross-study flags.
    fields=['']*6
    if z['kind']=='opt':
        learning={'frozen':'Fixed','fit':'Fitted','rl':'Policy'}[z['learning']]
        timer={'local':'Local','none':'None','model':'App.','service':'Service'}[z['endpoint']]
        fields=[z['scope'].title(),learning,timer,z['strong'],z['multi'],z['holdout']]
    return [f'{i:03}',z['id'],z['date'],z['short_name'],z['kind'].title(),*fields,
            z['title'],z['read_url'],z['date_basis'],lane(z)]
save('atlas','number id date short Role Edit Learning Timer B D H title link date_basis lane',
     [index_row(i,z) for i,z in enumerate(reports,1)])
atlas=list(csv.DictReader((R/'atlas.csv').open()))
by_id={r['id']:r for r in m if r['depth']=='sections'}
assert len(atlas)==len(by_id) and set(by_id)=={r['id']for r in atlas}
lines=[]
for i,a in enumerate(atlas):
    if i%32==0:
        if i==0:lines.extend([r'\clearpage',r'\section{Chronological index}\label{app:index}'])
        else:lines.append(r'\clearpage')
        lines.extend([r'\subsection{Reports '+a['number']+'--'+atlas[min(i+31,len(atlas)-1)]['number']+'}',
            r'\begingroup\small\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.33}',
            r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l l l l l l l l c c c@{}}',
            r'\toprule No. & Date & ID & Report & Role & Edit & Learning & Timer & B & D & H \\ \midrule'])
    key=a['short'].replace('μ',r'$\mu$')
    link=a['link'].replace('%',r'\%').replace('#',r'\#')
    key=r'\href{'+link+'}{'+key+'}'
    flags=[{'Y':'Y','NR':'--','NA':r'$\cdot$','':''}[a[k]] for k in ('B','D','H')]
    lines.append(row(a['number'],a['date'],a['id'],key+r'~\cite{'+a['id']+'}',
                     a['Role'],a['Edit'],a['Learning'],a['Timer'],*flags))
    if (i+1)%32==0 or i+1==len(atlas):lines.extend([r'\bottomrule\end{tabular*}\par\smallskip\indexlegend\endgroup'])
tex('catalogue',lines)
details=['method','target','finding','locator']
entries=[{**a,**{k:by_id[a['id']][k] for k in details}} for a in atlas]
payload=json.dumps(entries,ensure_ascii=False).replace('<',r'\u003c')
template=(base/'explorer.template.html').read_text(encoding='utf-8')
(R/'index.html').write_text(template.replace('__STUDIES__',payload),encoding='utf-8')

def entry(k):
    return by_id[k]['short_name']+r'~\cite{'+k+'}'

connections=[]
for edge in tsv('lineage'):
    source,target=edge['source'],edge['target']
    pages=edge['target_pdf_pages']
    pdf=by_id[target]['read_url'].replace('/abs/','/pdf/')
    page=pages.split('-')[0].split(',')[0]
    pointer=r'\href{'+pdf+r'\#page='+page+'}{'+('p.~' if pages.isdigit() else 'pp.~')+pages.replace('-','--')+'}'
    kind={'adaptation':'Adaptation','tasks':'Task reuse','audit':'Audit'}[edge['relation']]
    connections.append(row(entry(source)+r'\newline $\to$ '+entry(target),
                           r'\textit{'+kind+', '+pointer+r'.} '+edge['evidence'])+r' \addlinespace[3pt]')
tex('lineage',connections)

def organizations(value):
    return value.replace('&',r'\&').replace(' | ',r' \textperiodcentered{} ')

institutions=[]
for a in tsv('affiliations'):
    k=a['id']
    rec=by_id[k]
    paper=r'\href{'+rec['read_url'].replace('/abs/','/pdf/')+r'\#page=1}{'+rec['short_name']+'}'
    orgs=organizations(a['affiliations'])
    if a['additional']:
        orgs+=r'\newline\textit{Additional affiliations.} '+organizations(a['additional'])
    institutions.append(row(paper+'~('+k+')',orgs)+r' \addlinespace[1pt]')
tex('affiliations',institutions)

# Title screening is a local diagnostic. Ranked source behavior is unobserved.
import re
seed_reports=[r for r in m if r['depth']=='sections' and r['origin']=='collection']
patterns={
    'hardware':r'\b(kernel|kernels|CUDA|Triton|GPU)\b',
    'model':r'\b(LLMs?|language models?|agents?|agentic)\b',
    'serving':r'\b(serving|inference)\b',
    'megakernel':r'mega[- ]?kernel',
    'platform':r'\b(Ascend|Metal|TPU)s?\b'}
save('seed_overlap','id returned sources type scope timer '+' '.join(patterns),
     [(r['id'],int(bool(matched[r['id']])),','.join(sorted(matched[r['id']])),r['kind'],r['scope'],r['endpoint'],
       *[int(bool(re.search(p,r['title'],re.I))) for p in patterns.values()]) for r in seed_reports])
save('retrieval_sensitivity','set n engine service BDH',[
    (name,len(part),sum(r['scope']=='engine' for r in part),sum(bits(r)[4] for r in part),sum(bits(r)[6] for r in part))
    for name,part in [('seed',list(seed.values())),('missed',[r for r in seed.values() if not matched[r['id']]]),
                      ('electronic',[r for r in o if matched[r['id']]]),('union',o)]])

systems=tsv('systems_titles')
terms=re.compile(r'\b(serving|inference|kernels?|agents?|agentic|CUDA|Triton|vLLM|SGLang)\b|mega[- ]?kernel',re.I)
assert len({(r['venue'],r['title']) for r in systems})==len(systems)
assert all(bool(terms.search(r['title']))==bool(r['screen']) for r in systems)
venues=Counter(r['venue'] for r in systems)
hits_by_venue=Counter(r['venue'] for r in systems if r['screen'])
save('systems_screen','venue titles hits',[(v,n,hits_by_venue[v]) for v,n in venues.items()])

# A report can name several devices and several languages. A co-mention does not pair them.
platforms={'NVIDIA':r'\b(NVIDIA|[HG]?B[23]00|GH200|GB10|H20|H[12]00|A[468]?00|A[468]0|A[18]00|A[56]000|V100|L40S?|RTX|GTX|Jetson|SM10[03])\b',
           'Ascend':r'\bAscend','AMD':r'\b(AMD|MI[123]\d\d[A-Z]?)\b','Trainium':r'\b(Trainium|Trn1)',
           'Intel':r'\bIntel\b','Apple':r'\b(Apple|M[14] Pro)\b','TPU':r'\bTPUs?\b','MTIA':r'\bMTIA\b'}
languages={'CUDA':r'\bCUDA\b','Triton':r'\bTriton\b(?! Inference Server)','Ascend C':r'\bAscend ?C\b','HIP':r'\bHIP\b',
           'CuTe':r'\bCuTe\b','PTX':r'\bPTX\b','Metal':r'\bMetal\b','TileLang':r'\bTileLang\b','MUSA':r'\bMUSA\b'}
def tags(patterns,target):
    return [k for k,pat in patterns.items() if re.search(pat,target,re.I)]

tagged=[]
for r in o:
    hardware_tags=tags(platforms,r['target'])
    if r['id'] in ('S0186','S0468','S0470'):
        hardware_tags=[]  # The named hardware is only documented as a training device in this field.
    tagged.append((r['id'],hardware_tags,tags(languages,r['target'])))
save('target_tags','id platforms languages',[(k,'|'.join(h),'|'.join(l)) for k,h,l in tagged])
save('target_counts','axis tag reports',[(name,k,sum(k in t[i] for t in tagged))
    for name,i,dct in [('platform',1,platforms),('language',2,languages)] for k in dct])
periods=defaultdict(Counter)
for r in o:
    when=r['date']
    period=when[:4]+'Q'+str((int(when[5:7])-1)//3+1) if len(when)>4 else when+'-undated'
    periods[period].update([r['scope'],r['endpoint']])
quarter_rows=[]
quarter_lines=[]
for label,counts in sorted(periods.items(),key=lambda item:(item[0].endswith('undated'),item[0])):
    by_edit=[counts[k] for k in ('knob','kernel','graph','engine')]
    by_timer=[counts[k] for k in ('none','local','model','service')]
    assert sum(by_edit)==sum(by_timer)
    values=[sum(by_edit),*by_edit,*by_timer]
    quarter_rows.append([label,*values])
    quarter_lines.append(row(label.replace('Q','~Q').replace('-undated',' (year only)'),*values))
save('quarters','period n knob kernel graph engine none local model service',quarter_rows)
tex('quarters',quarter_lines)
systems=tsv('representatives')
system_lines=[]
last=None
for s in systems:
    r=by_id[s['id']]
    if r['scope']!=last:
        if last:system_lines.append(r'\midrule')
        last=r['scope']
        heading={'knob':'Knobs and template parameters','kernel':'Kernel implementations','graph':'Graph boundaries and cross-kernel schedules','engine':'Engine code and runtime policy'}[last]
        system_lines.append(r'\multicolumn{5}{@{}l}{\textit{'+heading+r'}} \\')
    system_lines.append(row(s['system']+r'~\cite{'+s['id']+'}',s['level'],s['control'],s['signal'],s['target']))
tex('systems',system_lines)

print("Rebuilt quantitative results and manuscript tables.")
