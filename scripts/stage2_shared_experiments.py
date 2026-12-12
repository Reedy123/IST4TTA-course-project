"""生成有限开发/验证计划；显式--execute才执行GPU实验，不创建或租用算力。"""
import argparse,json,sys,subprocess,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.final_protocol import command, digest, SOURCE_SHA
DEV=['gaussian_noise','motion_blur','fog','jpeg_compression']
ALL=['gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression']

def main():
    """每组使用新进程和新输出目录，沿用正式启动参数，不跳过最终八视图评估。"""
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['dev','holdout','full'],default='dev');p.add_argument('--python',default=sys.executable);p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    repo=Path(__file__).resolve().parents[1];out=Path(a.output).resolve()
    if out.exists():raise SystemExit('输出目录已存在，拒绝覆盖')
    out.mkdir(parents=True)
    scenes=DEV if a.phase=='dev' else [c for c in ALL if c not in DEV] if a.phase=='holdout' else ALL
    seeds=[42] if a.phase=='dev' else [43,44] if a.phase=='holdout' else [42,43,44]
    rows=[]
    for seed in seeds:
      for corruption in scenes:
       for tag,mode,on in [('Original','Original',False),('Ours','Ours',False),('Ours-Prototype','Ours',True),('Ours-Residual','Ours',False),('Ours-Covariance','Ours',False)]:
        cmd=command(repo,out/f'{seed}-{corruption}-{tag}',mode,DEV[0]);cmd[0]=a.python;cmd[cmd.index('--corruption')+1]=corruption;cmd[cmd.index('--seed')+1]=str(seed);cmd[cmd.index('--dataset_path')+1]=str(Path(a.data).resolve());cmd[cmd.index(str(repo/'online_final.py'))]=str(repo/'online_prototype.py');cmd.remove('--audit_faiss')
        if on:cmd.append('--class_prototypes')
        if tag in ('Ours-Residual','Ours-Covariance'):
            cmd[cmd.index(str(repo/'online_prototype.py'))]=str(repo/'online_metric.py');cmd+=['--distance_metric','residual' if tag=='Ours-Residual' else 'covariance']
        rows.append(dict(seed=seed,corruption=corruption,variant=tag,command=cmd))
    manifest=dict(metric=dict(shrinkage=.5,floor=.1,ceiling=10.,trace_normalized=True),shared_controls=True,phase=a.phase,runs=rows,prototype=dict(confidence=.9,agreement=.75,momentum=.9,minimum=3),source_sha256={str(p.relative_to(repo)):digest(p) for p in [repo/'online_prototype.py',repo/'online_metric.py',repo/'experiments/residual_metric.py',repo/'experiments/metric_runtime.py']},note='开发场景42不可作为独立验证；完整135组包含开发场景，分层汇报')
    (out/'plan.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    if a.execute:
      import torch,faiss
      if not torch.cuda.is_available() or not hasattr(faiss,'StandardGpuResources'):raise SystemExit('缺少CUDA或FAISS GPU，已保存计划，未运行')
      weight=repo/'data/ModelZoo/Hendrycks2020AugMixWRN.pt'
      if not weight.is_file() or digest(weight)!=SOURCE_SHA:raise SystemExit('源权重缺失或摘要不匹配')
      hashes=json.loads((repo/'reproduction/manifests/formal-protocol.json').read_text())['data_sha256']
      for scene in scenes:
          path=Path(a.data)/'CIFAR-10-C'/f'{scene}.npy'
          if not path.is_file() or digest(path)!=hashes[scene]:raise SystemExit(f'数据缺失或摘要不匹配：{scene}')
      for row in rows:
          subprocess.run(row['command'],cwd=repo,check=True)
          directory=Path(row['command'][row['command'].index('--save_path')+1])
          checkpoints=list(directory.glob('*adapt.pth'))
          if len(checkpoints)!=1:raise RuntimeError('适应检查点数量异常')
          evaluation=[a.python,str(repo/'experiments/prototype_evaluate.py'),'--repo',str(repo),'--data',str(Path(a.data).resolve()),'--corruption',row['corruption'],'--adapted',str(checkpoints[0]),'--out',str(directory/'shared-evaluation')]
          subprocess.run(evaluation,cwd=repo,check=True)
    print(f'{len(rows)}组计划已生成；执行={a.execute}')
if __name__=='__main__':main()
