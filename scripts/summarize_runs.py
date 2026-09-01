#!/usr/bin/env python3
from pathlib import Path
import json, argparse
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--outputs',default='outputs');a=p.parse_args()
groups={}
for f in Path(a.outputs).glob('*.json'):
    r=json.loads(f.read_text());k=(r['model'],r['dataset']);groups.setdefault(k,[]).append(r)
for k,rs in sorted(groups.items()):
    print('\n',k,'n=',len(rs))
    for phase in ['before','after']:
        print(phase,end=' ')
        for m in ['Acc','NLL','ECE']:
            v=np.array([x[phase][m] for x in rs]);print(f'{m}={v.mean():.4f}±{v.std(ddof=1) if len(v)>1 else 0:.4f}',end='  ')
        print()
    for m in ['BIR_before','BIR_after']:
        v=np.array([x[m] for x in rs]);print(f'{m}={v.mean():.4f}±{v.std(ddof=1) if len(v)>1 else 0:.4f}')
