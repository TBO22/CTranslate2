import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--baseline-python', required=True)
p.add_argument('--candidate-python', required=True)
p.add_argument('--baseline-path')
p.add_argument('--candidate-path')
p.add_argument('--candidate-library')
p.add_argument('--inputs', required=True, type=Path)
p.add_argument('--models', required=True, type=Path)
p.add_argument('--output', required=True, type=Path)
p.add_argument('--repeats', type=int, default=4)
p.add_argument('--fixed', type=int, default=512)
p.add_argument('--mode', choices=('both','natural','fixed'), default='both')
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
probe=Path(__file__).with_name('gemma_gate_probe.py')
records={}
for fixed in ((0,a.fixed) if a.mode=='both' else (0,) if a.mode=='natural' else (a.fixed,)):
    mode='fixed' if fixed else 'natural'
    records[mode]={label:[] for label in ('baseline','candidate')}
    for repeat in range(a.repeats):
        labels=('baseline','candidate') if repeat%2==0 else ('candidate','baseline')
        for label in labels:
            env=dict(os.environ,VECLIB_MAXIMUM_THREADS='2')
            path=getattr(a,label+'_path')
            if path: env['PYTHONPATH']=path
            if label=='candidate' and a.candidate_library:
                env['DYLD_LIBRARY_PATH']=a.candidate_library
            else:
                env.pop('DYLD_LIBRARY_PATH',None)
            # Natural mode mirrors the gate's independently converted models.
            # Fixed mode shares candidate model bytes to isolate runtime cost.
            model=a.models/(label if fixed==0 else 'candidate')
            out=a.output/f'{mode}-{repeat}-{label}.json'
            cmd=[getattr(a,label+'_python'),str(probe),'measure','--model',str(model),
                 '--inputs',str(a.inputs),'--output',str(out),'--fixed',str(fixed)]
            subprocess.run(cmd,env=env,check=True)
            records[mode][label].append(json.loads(out.read_text()))
summary={}
for mode,labels in records.items():
    base,cand=labels['baseline'],labels['candidate']
    b=statistics.median(r['returned_tokens_per_s'] for r in base)
    c=statistics.median(r['returned_tokens_per_s'] for r in cand)
    summary[mode]=dict(baseline_tokens_per_s=b,candidate_tokens_per_s=c,
        change_percent=100*(c/b-1),
        exact_sequences=all(x['sequences']==y['sequences'] for x,y in zip(base,cand)),
        equal_generated_work=all(x['generated_lengths']==y['generated_lengths'] for x,y in zip(base,cand)),
        records={label:[{k:v for k,v in r.items() if k!='sequences'} for r in values]
                 for label,values in labels.items()})
(a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
