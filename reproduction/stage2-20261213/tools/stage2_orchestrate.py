"""有限验收与固定20组调度：任一断言失败立即停止，禁止自动调参。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np

REPO=Path('/home/featurize/work/IST-metric-stage2-fixed')
ROOT=Path('/home/featurize/work/ist-stage2-fixed-20261213-r02')
DATA=Path('/home/featurize/ist-stage2-data')
PYTHON='/home/featurize/work/envs/ist310/bin/python'
sys.path.insert(0,str(REPO))
from experiments.final_protocol import command,digest,SOURCE_SHA
NATIVE_RUN=subprocess.run


def monitored(cmd,log):
    """保存进程日志并采样整卡显存，所有方法使用相同监测规则。"""
    samples=[];stop=threading.Event()
    def sample():
        """外部采样包括FAISS分配，单列采样峰值不冒充精确瞬时峰值。"""
        while not stop.is_set():
            try:
                x=NATIVE_RUN(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
                samples.append(dict(time=time.time(),used_mib=int(x.stdout.strip().splitlines()[0])))
            except Exception:pass
            stop.wait(1)
    worker=threading.Thread(target=sample,daemon=True);worker.start()
    try:
        with Path(log).open('w') as f:NATIVE_RUN(cmd,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,check=True)
    finally:
        stop.set();worker.join()
        Path(str(log)+'.gpu.json').write_text(json.dumps(dict(interval_seconds=1,sampled_device_peak_mib=max((x['used_mib'] for x in samples),default=None),samples=samples),indent=2))


def validate_data():
    """核对四种扰动完整SHA256和清洁CIFAR官方完整性，不下载替代数据。"""
    from torchvision.datasets import CIFAR10
    clean=CIFAR10(str(DATA),train=False,download=False)
    hashes=json.loads((REPO/'reproduction/manifests/formal-protocol.json').read_text())['data_sha256']
    result={}
    for scene in ['gaussian_noise','motion_blur','fog','jpeg_compression']:
        p=DATA/'CIFAR-10-C'/f'{scene}.npy';value=digest(p);assert value==hashes[scene],scene
        a=np.load(p,mmap_mode='r',allow_pickle=False);assert a.shape==(50000,32,32,3) and a.dtype==np.uint8
        result[scene]=dict(sha256=value,shape=list(a.shape))
    assert digest(REPO/'data/ModelZoo/Hendrycks2020AugMixWRN.pt')==SOURCE_SHA
    result['clean_files']={p.name:digest(p) for p in (DATA/'cifar-10-batches-py').iterdir() if p.is_file()}
    result['clean_test_count']=len(clean);(ROOT/'data-verification.json').write_text(json.dumps(result,indent=2))


def main():
    """严格执行CPU通过、GPU机制、尾批及数据通过之后才放行正式计划。"""
    ROOT.mkdir(exist_ok=False)
    cpu=Path('/home/featurize/work/ist-stage2-cpu-regression.log').read_text();assert '\nOK\n' in cpu
    # 环境验证复用部署工具的真实双导入、稀疏PLCA和NCCL检查，跳过不适用于课程分支的官方零差异检查。
    code="import importlib.util; s=importlib.util.spec_from_file_location('verify','deploy/02_verify.py'); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.environment();m.weights(__import__('pathlib').Path.cwd())"
    monitored([PYTHON,'-c',code],ROOT/'environment.log')
    smoke=ROOT/'smoke';smoke.mkdir()
    rows=[]
    for tag,entry,mode,extra in [('old','online_final.py','Ours',[]),('off','online_metric.py','Ours',[]),('Original','online_prototype.py','Original',[]),('Ours','online_prototype.py','Ours',[]),('Ours-Prototype','online_prototype.py','Ours',['--class_prototypes']),('Ours-Residual','online_metric.py','Ours',['--distance_metric','residual']),('Ours-Covariance','online_metric.py','Ours',['--distance_metric','covariance'])]:
        c=command(REPO,smoke/tag,mode,'gaussian_noise',2);c[c.index(str(REPO/'online_final.py'))]=str(REPO/entry);c[c.index('--dataset_path')+1]=str(DATA);c+=['--capture_faiss']+extra
        rows.append((tag,c));(smoke/'commands.json').write_text(json.dumps(rows,indent=2));monitored(c,smoke/(tag+'.log'))
    monitored([PYTHON,str(REPO/'stage2_gpu_audit.py'),str(smoke)],ROOT/'mechanism-audit.log')
    tail=ROOT/'tail';tail.mkdir()
    for tag,c in rows[3:]:
        c=c.copy();entry=next(x for x in c if x.endswith('.py'));i=c.index(entry);c[i:i+1]=[str(REPO/'stage2_tail_entry.py'),Path(entry).name];c[c.index('--save_path')+1]=str(tail/tag)
        monitored(c,tail/(tag+'.log'))
        batches=[json.loads(s) for s in (tail/tag/'profile-batches.jsonl').read_text().splitlines()];assert [x['images'] for x in batches]==[128,16]
        state=__import__('torch').load(next((tail/tag).glob('*adapt.pth')),map_location='cpu');assert all(__import__('torch').isfinite(v).all() for v in state.values())
    validate_data()
    (ROOT/'acceptance-passed.json').write_text(json.dumps(dict(cpu=True,environment=True,mechanisms=True,tail=True,data=True),indent=2))
    # 执行已有共享脚本；仅拦截子进程以保存日志及采样显存，不改变命令、参数或计时边界。
    import runpy
    counter=[0]
    def logged_run(cmd,*args,**kwargs):
        """共享脚本子进程统一观察，失败直接向上传播。"""
        counter[0]+=1
        monitored(cmd,ROOT/f'formal-process-{counter[0]:02d}.log')
        return subprocess.CompletedProcess(cmd,0)
    subprocess.run=logged_run
    sys.argv=['stage2_shared_experiments.py','--phase','dev','--data',str(DATA),'--output',str(ROOT/'exploration'),'--execute']
    runpy.run_path(str(REPO/'scripts/stage2_shared_experiments.py'),run_name='__main__')
    (ROOT/'completed.json').write_text(json.dumps(dict(runs=20,finished=time.time())))

if __name__=='__main__':main()
