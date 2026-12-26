"""Prepare a masked coding packet or score the returned, unadjudicated form."""
from collections import Counter, defaultdict
from pathlib import Path
from fractions import Fraction
import argparse, csv, io, random, zipfile

base=Path(__file__).resolve().parent
fields=dict(scope='knob kernel graph engine',learning='frozen fit rl',endpoint='none local model service',
            strong='Y NR NA',multi='Y NR NA',holdout='Y NR')
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t' if path.suffix=='.tsv' else ','))

def sample():
    reports={z['id']:z for z in read(base/'data/matrix.csv') if z['population']=='optimizer'}
    cells=defaultdict(list)
    for k,z in sorted(reports.items()):
        if z['origin']=='search':
            cells[z['scope'],z['endpoint']].append(k)
    rng=random.Random(20261216)
    quota={c:(27-len(cells))*(len(a)-1) for c,a in cells.items()}
    denom=sum(len(a)-1 for a in cells.values())
    counts={c:1+q//denom for c,q in quota.items()}
    for c in sorted(cells,key=lambda c:(-(quota[c]%denom),c))[:27-sum(counts.values())]:
        counts[c]+=1
    weights={k:Fraction(len(cells[c]),n) for c,n in counts.items() for k in rng.sample(cells[c],n)}
    joint={k for k,z in reports.items() if all(z[f]=='Y' for f in ('strong','multi','holdout'))}
    boundary={'R061','R092','R088','S0310'}
    integrated={k for k,z in reports.items() if z['scope']=='kernel' and z['endpoint'] in ('model','service')}
    chosen=sorted(set(weights)|joint|boundary|integrated)
    rng.shuffle(chosen)
    return {f'P{i:02}':(reports[k],weights.get(k,0),k in joint,k in boundary)
            for i,k in enumerate(chosen,1)}

def prepare(path,cases):
    stream=io.StringIO(newline='')
    writer=csv.writer(stream)
    writer.writerow(['case','title','source',*fields,'evidence','notes'])
    for code,(report,*_) in cases.items():
        writer.writerow([code,report['title'],report['read_url'],*['']*(len(fields)+2)])
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr('ratings.csv',stream.getvalue().encode('utf-8-sig'))
        bundle.write(base/'reviewer-guide.md','instructions.md')
    print(f'{len(cases)} unique papers. Send only the packet to the reader.')

def score(path,cases,out):
    forms=read(path)
    by_code={r['case']:r for r in forms}
    if len(forms)!=len(cases) or set(by_code)!=set(cases):
        raise SystemExit('Expected exactly one row for every blinded case.')
    for code,(ref,*_) in cases.items():
        r=by_code[code]
        if r['source']!=ref['read_url'] or not r['evidence'].strip():
            raise SystemExit(f'{code} needs the original source link and evidence locations.')
        for f,values in fields.items():
            if r[f] not in values.split():
                raise SystemExit(f'{code} needs a {f} value from {values}.')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'paired.csv').open('x',newline='',encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['case','id','weight','joint','boundary','field','matrix','reader','evidence','notes'])
        for code,(ref,weight,joint,boundary) in cases.items():
            r=by_code[code]
            for f in fields:
                w.writerow([code,ref['id'],float(weight),joint,boundary,f,ref[f],r[f],r['evidence'],r['notes']])
    with (out/'agreement.csv').open('x',newline='',encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['field','cases','raw_agree','weighted_agreement','expected','weighted_kappa'])
        for f in fields:
            pairs=[(ref[f],by_code[code][f],wt) for code,(ref,wt,*_) in cases.items() if wt]
            a,b=Counter(),Counter()
            for x,y,weight in pairs:
                a[x]+=weight
                b[y]+=weight
            total=sum(a.values())
            obs=sum(z for x,y,z in pairs if x==y)/total
            exp=sum(a[k]*b[k] for k in a)/total**2
            w.writerow([f,len(pairs),sum(x==y for x,y,_ in pairs),float(obs),float(exp),float((obs-exp)/(1-exp)) if exp<1 else 'undefined'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    job=parser.add_mutually_exclusive_group(required=True)
    job.add_argument('--prepare',type=Path,metavar='NEW_ZIP')
    job.add_argument('--score',type=Path,metavar='RETURNED_CSV')
    parser.add_argument('--out',type=Path,default=Path('adjudication'))
    a=parser.parse_args()
    if a.prepare:
        prepare(a.prepare,sample())
    else:
        score(a.score,sample(),a.out)
