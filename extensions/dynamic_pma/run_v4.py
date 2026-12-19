"""Single GPU adaptation and paired evaluation. Each invocation uses a fresh folder."""
import os
os.environ.update(MKL_THREADING_LAYER='GNU',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import sys, json, argparse, subprocess, time, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.final_protocol import digest, SOURCE_SHA, CORRUPTIONS
from experiments.complete_protocol import command
CONFIG=json.loads((HERE/"config.json").read_text())
if CONFIG["seed"] != 42: raise ValueError("This protocol requires seed 42")


VARIANTS=['caal','pma','both','control','fixed086']

def read(path):
    return json.loads(path.read_text())

def train_cmd(folder,c,v,smoke=False):
    old=command(ROOT,folder,'Ours',c,CONFIG['seed'],int(smoke))
    args=old[old.index('--mode'):]
    args.remove('--audit_faiss')
    return [sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=1',
            str(HERE/'online_v4.py'),'--local_rank','0','--variant',v]+args

def evaluate(ckpt,c,y,smoke=False):
    import torch
    from experiments.complete_evaluate import SharedViews,predict,state_hash
    from dataset import get_transforms
    from model import load_model
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.manual_seed(42)
    model=load_model('WRN-40-2',pretrained=False,num_classes=10,device='cuda')
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True),strict=True)
    model.eval().requires_grad_(False)
    before=state_hash(model)
    loader=torch.utils.data.DataLoader(SharedViews(Path('data'),42,*get_transforms('cifar10-c'),c),
                                       batch_size=128,shuffle=False,num_workers=2)
    if smoke:
        loader=torch.utils.data.DataLoader(torch.utils.data.Subset(loader.dataset,range(16)),batch_size=16)
    legacy=[]; mixed=[]; n=0
    torch.cuda.synchronize()
    start=time.monotonic()
    with torch.inference_mode():
        for idx,labels,center,views in loader:
            b=len(idx)
            assert idx.tolist()==list(range(n,n+b)) and np.array_equal(labels.numpy(),y[n:n+b])
            p=predict(model,views.flatten(0,1)).reshape(b,8,10)
            anchors=torch.stack((center,center.flip(-1)),1).flatten(0,1)
            q=predict(model,anchors).reshape(b,2,10)
            for arr,dest in [(p,legacy),(torch.cat((p[:,:6],q),dim=1),mixed)]:
                assert torch.isfinite(arr).all()
                dest.extend((arr.square().flatten(1).argmax(-1)%10).tolist())
            n+=b
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    assert n==len(y) and before==state_hash(model)
    return np.array(legacy),np.array(mixed),seconds

def accuracy(p,y):
    return round(float((p==y).mean()*100),5)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--cases',choices=CORRUPTIONS,nargs='+',default=CONFIG['cases'])
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--checkpoint',type=Path,help='Evaluate one trusted checkpoint with a single case')
    parser.add_argument('--out',type=Path,default=Path('results_dynamic_pma'))
    a=parser.parse_args()
    os.chdir(ROOT)
    if a.checkpoint and len(a.cases)!=1:parser.error('Specify one --cases value')
    if len(set(a.cases))!=len(a.cases):parser.error('Duplicate case')
    if a.dry_run:
        for c in a.cases:print('evaluate',a.checkpoint,c) if a.checkpoint else print(train_cmd('example',c,a.variant,a.smoke))
        return
    if not __debug__:raise RuntimeError('Assertions required')
    if not a.checkpoint and digest(Path('data/ModelZoo/Hendrycks2020AugMixWRN.pt'))!=SOURCE_SHA:
        raise RuntimeError('Source weight mismatch')
    env=dict(os.environ,PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''))
    for c in a.cases:
        root=a.out/('smoke' if a.smoke else 'full')/a.variant/c
        root.mkdir(parents=True,exist_ok=True)
        folder=Path(tempfile.mkdtemp(dir=root,prefix='run_')).resolve()
        print('Output:',folder,flush=True)
        cmd=train_cmd(folder/'adapt',c,a.variant,a.smoke)
        (folder/'command.json').write_text(json.dumps(sys.argv if a.checkpoint else cmd,indent=2))
        if a.checkpoint:
            ck=a.checkpoint
        else:
            subprocess.run(cmd,env=env,check=True)
            ck,=(folder/'adapt').glob('*_adapt.pth')
        from torchvision.datasets import CIFAR10
        y=np.array(CIFAR10('data',train=False,download=False).targets)
        assert len(y)==10000
        if a.smoke:y=y[:16]
        l,m,t=evaluate(ck,c,y,a.smoke)
        np.savetxt(folder/'paired.csv',np.column_stack([np.arange(len(y)),y,l,m]),
                   fmt='%d',delimiter=',',header='index,label,legacy,mixed',comments='')
        result=dict(variant=a.variant,corruption=c,smoke=a.smoke,n=len(y),legacy_pct=accuracy(l,y),
                    mixed_pct=accuracy(m,y),mixed_minus_legacy_pp=round(accuracy(m,y)-accuracy(l,y),5),
                    checkpoint_sha256=digest(ck),joint_eval_s=t,eval_only=bool(a.checkpoint))
        if not a.checkpoint:
            result['adapt_s']=read(folder/'adapt/profile-summary.json')['adaptation_wall_seconds']
        (folder/'metrics.json').write_text(json.dumps(result,indent=2))
        print(result,flush=True)
if __name__=='__main__':main()
