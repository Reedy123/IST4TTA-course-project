"""同一预登记场景的两批机制取证，独立于20组正式准确率与计时统计。"""
import json
from pathlib import Path
import numpy as np
from stage2_orchestrate import ROOT,REPO,monitored
from experiments.residual_metric import transform


def audit(directory):
    """使用真实GPU捕获，统计候选集合变化及float16正权原型连接。"""
    def load(tag,step):
        """读取指定批次的FAISS搜索捕获。"""
        return np.load(directory/tag/'faiss-inputs'/f'{step:03d}.npz')
    base=load('Ours',1);proto=load('Ours-Prototype',1)
    for key in ['X','distances','indices']:np.testing.assert_array_equal(base[key],proto[key])
    coverage=[json.loads(s) for s in (directory/'Ours-Prototype/prototype-coverage.jsonl').read_text().splitlines()]
    p=coverage[1]['prototype_nodes_read'];assert p>0
    graph=load('Ours-Prototype',2);reference=load('Ours',2)
    np.testing.assert_array_equal(graph['X'][p:],reference['X'])
    d=graph['distances'].astype(np.float16);rel=(np.float16(1)-d/(d.max(1,keepdims=True)+np.float16(1e-8))).astype(np.float16);rel[:,0]=1
    valid=(rel**3).astype(np.float16)[:,1:]>0;idx=graph['indices'][:,1:]
    forward=int(((idx[p:]<p)&valid[p:]).sum());reverse=int(((idx[:p]>=p)&valid[:p]).sum());assert forward+reverse>0
    result=dict(prototype_nodes=p,positive_current_to_prototype=forward,positive_prototype_to_current=reverse)
    left=np.load(directory/'Ours/pseudo-inputs/001.npz')['pseudo'];right=np.load(directory/'Ours-Prototype/pseudo-inputs/001.npz')['pseudo']
    result['prototype_pseudo_changed_fraction']=float(np.mean(left.argmax(-1)!=right.argmax(-1)))
    for tag,mode in [('Ours-Residual','residual'),('Ours-Covariance','covariance')]:
        actual=load(tag,1);np.testing.assert_allclose(actual['X'],transform(base['X'],8,mode),rtol=1e-6,atol=1e-6)
        overlap=np.array([len(set(x)&set(y))/len(x) for x,y in zip(base['indices'][:,1:],actual['indices'][:,1:])])
        result[mode]=dict(changed_set_fraction=float(np.mean(overlap<1)),mean_overlap=float(overlap.mean()))
        assert result[mode]['changed_set_fraction']>0
    return result


def main():
    """只在20组完成后运行既定扰动的短程取证，不作评估或调参。"""
    plan=json.loads((ROOT/'exploration/plan.json').read_text())
    assert len(list((ROOT/'exploration').glob('*/shared-evaluation/results.json')))==20
    result={'gaussian_noise':audit(ROOT/'smoke')}
    out=ROOT/'scene-diagnostics';out.mkdir(exist_ok=False)
    for scene in ['motion_blur','fog','jpeg_compression']:
        destination=out/scene;destination.mkdir()
        for row in plan['runs']:
            if row['corruption']!=scene or row['variant']=='Original':continue
            c=row['command'].copy();c[c.index('--max_batches')+1]='2';c[c.index('--save_path')+1]=str(destination/row['variant']);c+=['--audit_faiss','--capture_faiss']
            monitored(c,destination/(row['variant']+'.log'))
        result[scene]=audit(destination)
        (out/'mechanisms.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
