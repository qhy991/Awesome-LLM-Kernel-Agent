"""Compare the survey with three pinned public files or their local Git commits."""
from urllib.request import urlopen
import argparse,csv,json,re,subprocess
from pathlib import Path
import json5

DATA=Path(__file__).resolve().parent/'data'
REGISTRY='25170ff5bee4ff6164cd0fc553cd6edc0936fac8'
TASK='386cc8265c97b4a910caaf94bc313f7ede6aea7a'
SITE='511f554bcdcb42274adba58ce7b62ebe54c25564'

def show(repo,sha,path):
    if repo is None:
        project={REGISTRY:'qhy991/Awesome-LLM-Kernel-Agent',
                 TASK:'ultrafast-bench/ultrafast-bench',
                 SITE:'ultrafast-bench/ultrafast-bench.github.io'}[sha]
        url=f'https://raw.githubusercontent.com/{project}/{sha}/{path}'
        with urlopen(url,timeout=45) as response:
            return response.read().decode('utf-8')
    return subprocess.check_output(['git','-C',str(repo),'show',sha+':'+path],text=True)

def same(x,y,what):
    if x!=y: raise ValueError(f'Mismatch in {what}: {x!r} versus {y!r}')

def registry(repo):
    rows={}
    text=show(repo,REGISTRY,'README.md')
    for line,s in enumerate(text.splitlines(),1):
        if not (451<=line<=758 and s.startswith('|')):continue
        m=re.search(r'\[\*\*(.*?)\*\*\]\(([^)]+)\)',s)
        if not m and line>748:m=re.search(r'\[(.*?)\]\((https://[^)]+)\)',s)
        if not m:continue
        title,url=m.groups()
        arxiv=re.search(r'arxiv.org/(?:abs|pdf|html)/(\d{4}\.\d+)',url)
        k=arxiv[1] if arxiv else url.rstrip('/')
        if k not in rows:rows[k]=(title,url,[])
        rows[k][2].append(str(line))
    with (DATA/'matrix.csv').open() as f:
        deposited=[z for z in csv.DictReader(f) if z['origin']=='collection']
    for (title,url,lines),item in zip(rows.values(),deposited,strict=True):
        same([title,url,';'.join(lines)],[item[k] for k in ['list_title','list_url','list_lines']],item['id'])
    print(f'Matched {sum(len(v[2]) for v in rows.values())} placements and {len(rows)} records.')

def benchmark(task,site):
    text=show(site,SITE,'assets/js/data.js')
    d=json5.loads(text.split('window.UFB = ')[1].strip().rstrip(';'))
    b=json.loads(show(task,TASK,'tasks/dpsk-v41f-single-stream-decode/tests/baseline.json'))
    ms=list(b['external_ms_per_round'].values())
    same(ms,d['starter'],'public starter')
    same(d['acceptLen'],3.5,'equivalent token rate assumption')
    keys=['model','harness','effort','status','speedup','cost','outTok','steps','abJobs','variants','checks']
    rows=[['starter']+['']*len(keys)+ms]
    for group in ('agents','effortRuns'):
        rows.extend([group]+[e.get(k,'') for k in keys]+e['ms'] for e in d[group])
    for group in ('caseStudy24h','astra24h'):
        v=d[group]
        rows.extend([group,v['model'],v['harness'],v['effort'],e['kind'],e['speedup']]+['']*6+e['ms'] for e in v['checkpoints'])
    with (DATA/'ultrafast.csv').open() as f:
        reader=csv.reader(f)
        same(next(reader),['series']+keys+['ms1242','ms8192','ms32768','ms131072','note'],'header')
        for j,(a,b) in enumerate(zip(rows,reader,strict=True)):
            same([('' if x is None else str(x)) for x in a],b[:-1],'timing record '+str(j))
    print(f'Matched starter and {len(rows)-1} timing records. Notes and hidden scores are outside this check.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--online',action='store_true',help='Fetch three files at their recorded Git revisions.')
    p.add_argument('repos',type=Path,nargs='*',metavar='DIR',help='Local clones in collection, task, site order.')
    args=p.parse_args()
    if args.online and args.repos or not args.online and len(args.repos)!=3:
        p.error('Use --online or supply the three local repositories in collection, task, site order.')
    collection,task,site=(None,None,None) if args.online else args.repos
    registry(collection)
    benchmark(task,site)
