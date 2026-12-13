"""只读审计GPU短测的精确等价、首批原型、近邻变化及数值稳定性。"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import faiss
from experiments.final_protocol import exact_pair
from experiments.residual_metric import transform


def main():
    """失败即抛异常，所有诊断均基于捕获的真实GPU输入输出。"""
    root=Path(sys.argv[1]);result={}
    result['old_vs_metric_off']=exact_pair(root/'old',root/'off')
    result['old_vs_prototype_off']=exact_pair(root/'old',root/'Ours')
    def capture(tag,step):
        """读取实际GPU搜索捕获。"""
        return np.load(root/tag/'faiss-inputs'/f'{step:03d}.npz')
    a=capture('Ours',1);b=capture('Ours-Prototype',1)
    for key in ['X','distances','indices']:np.testing.assert_array_equal(a[key],b[key])
    for name in ['pseudo-audit.jsonl','input_trace.jsonl']:
        assert (root/'Ours'/name).read_text().splitlines()[0]==(root/'Ours-Prototype'/name).read_text().splitlines()[0]
    result['prototype_first_batch_exact']=True
    from unittest.mock import patch
    from utils.unlabeled_dataset import PseudoLabelDataset
    from PIL import Image
    samples=[Image.new('RGB',(32,32),(i,0,0)) for i in range(3)]
    with patch('torch.distributed.get_rank',return_value=0):
        grouped=PseudoLabelDataset(samples,['x'],extend=8,device='cpu',verbose=False)
    for i in range(24):assert grouped.samples[i] is samples[i//8]
    order=np.random.RandomState(42).permutation(24)
    grouped.set_features(order,np.array([[i//8,i%8] for i in order],dtype=np.float32))
    np.testing.assert_array_equal(np.array(grouped.features).reshape(3,8,2)[:,:,0],np.repeat(np.arange(3)[:,None],8,axis=1))
    result['real_dataset_eight_view_group_order']=True
    coverage=[json.loads(s) for s in (root/'Ours-Prototype'/'prototype-coverage.jsonl').read_text().splitlines()]
    assert coverage[0]['prototype_nodes_read']==0 and coverage[1]['prototype_nodes_read']>0
    graph=capture('Ours-Prototype',2);p=coverage[1]['prototype_nodes_read'];idx=graph['indices'][:,1:]
    # 原图将有向近邻关系对称化；任一方向相连即可进入传播图。
    current_to_proto=int((idx[p:]<p).sum());proto_to_current=int((idx[:p]>=p).sum())
    assert current_to_proto+proto_to_current>0
    result['prototype_edges']=dict(nodes=p,current_to_prototype=current_to_proto,prototype_to_current=proto_to_current)
    res=faiss.StandardGpuResources()
    for tag,mode in [('Ours-Residual','residual'),('Ours-Covariance','covariance')]:
        actual=capture(tag,1);expected=transform(a['X'],8,mode)
        np.testing.assert_allclose(actual['X'],expected,rtol=1e-6,atol=1e-6)
        index=faiss.GpuIndexFlatL2(res,a['X'].shape[1]);index.add(a['X']);_,raw=index.search(a['X'],int(actual['neighbors']))
        original=raw[:,1:];changed=actual['indices'][:,1:]
        overlap=np.array([len(set(x)&set(y))/len(x) for x,y in zip(original,changed)])
        fraction=float(np.mean(overlap<1));assert fraction>0
        result[tag]=dict(changed_neighbor_set_fraction=fraction,mean_overlap=float(overlap.mean()),transform_matches=True)
    for tag in ['old','off','Original','Ours','Ours-Prototype','Ours-Residual','Ours-Covariance']:
        directory=root/tag
        for f in (directory/'faiss-inputs').glob('*.npz'):
            z=np.load(f);assert np.isfinite(z['X']).all() and np.isfinite(z['distances']).all()
        state=torch.load(next(directory.glob('*adapt.pth')),map_location='cpu')
        assert all(torch.isfinite(v).all() for v in state.values())
        summary=json.loads((directory/'profile-summary.json').read_text());assert summary['peak_torch_allocated_bytes']>0
    result['finite_and_memory_all']=True
    (root/'mechanism-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
