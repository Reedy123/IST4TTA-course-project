"""汇总固定20组共享八视图结果、统一耗时、显存及伪标签诊断。"""
import csv
import json
from pathlib import Path
import statistics
import sys
import math
import torch

root=Path(sys.argv[1]);plan=json.loads((root/'exploration/plan.json').read_text());rows=[]
for i,item in enumerate(plan['runs']):
    p=Path(item['command'][item['command'].index('--save_path')+1])
    evaluation=json.loads((p/'shared-evaluation/results.json').read_text())
    profile=json.loads((p/'profile-summary.json').read_text())
    assert evaluation['count']==10000 and evaluation['state_unchanged']
    state=torch.load(next(p.glob('*adapt.pth')),map_location='cpu')
    assert all(torch.isfinite(v).all() for v in state.values())
    batches=[json.loads(s) for s in (p/'profile-batches.jsonl').read_text().splitlines()]
    assert len(batches)==79 and batches[-1]['images']==16 and sum(x['images'] for x in batches)==10000
    quality=[json.loads(x) for x in (p/'pseudo_quality.jsonl').read_text().splitlines()]
    count=sum(x['groups'] for x in quality)
    row=dict(corruption=item['corruption'],method=item['variant'],accuracy_percent=100*evaluation['accuracy']['ist']['eight'],adaptation_seconds=profile['adaptation_wall_seconds'],peak_torch_allocated_mib=profile['peak_torch_allocated_bytes']/1048576,peak_torch_reserved_mib=profile['peak_torch_reserved_bytes']/1048576,sampled_device_peak_mib=json.loads((root/f'formal-process-{2*i+1:02d}.log.gpu.json').read_text())['sampled_device_peak_mib'],raw_pseudo_percent=100*sum(x['raw_group_correct'] for x in quality)/count,corrected_pseudo_percent=100*sum(x['corrected_group_correct'] for x in quality)/count,groups=count,path=str(p))
    row['evaluation_input_sha256']=evaluation['input_sha256']
    assert count==10000
    assert all(math.isfinite(row[k]) for k in ['accuracy_percent','adaptation_seconds','raw_pseudo_percent','corrected_pseudo_percent'])
    if item['variant']=='Ours-Prototype':
        coverage=[json.loads(x) for x in (p/'prototype-coverage.jsonl').read_text().splitlines()]
        row['mean_prototype_nodes']=statistics.mean(x['prototype_nodes_read'] for x in coverage);row['max_prototype_nodes']=max(x['prototype_nodes_read'] for x in coverage)
    rows.append(row)
for scene in {x['corruption'] for x in rows}:
    assert len({x['evaluation_input_sha256'] for x in rows if x['corruption']==scene})==1
columns=list(dict.fromkeys(k for row in rows for k in row))
with (root/'comparison.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
averages=[]
for method in ['Original','Ours','Ours-Prototype','Ours-Residual','Ours-Covariance']:
    group=[x for x in rows if x['method']==method];assert len(group)==4
    averages.append(dict(method=method,**{k:statistics.mean(x[k] for x in group) for k in ['accuracy_percent','adaptation_seconds','peak_torch_allocated_mib','sampled_device_peak_mib','raw_pseudo_percent','corrected_pseudo_percent']}))
(root/'comparison.json').write_text(json.dumps(dict(runs=rows,averages=averages),indent=2))
print(json.dumps(averages,indent=2))
