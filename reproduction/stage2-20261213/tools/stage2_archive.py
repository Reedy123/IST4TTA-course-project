"""归档本轮日志、预测、摘要和修复源码，不重复打包大型权重或GPU捕获矩阵。"""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from stage2_orchestrate import ROOT,REPO


def main():
    """仅在全部诊断完成后归档，并记录所有源码摘要与压缩包摘要。"""
    assert (ROOT/'all-completed.json').is_file()
    (ROOT/'completed.json').write_text(json.dumps(dict(formal_runs=20,verified_completion_marker=True,reason='调度器末尾漏导入time，依据完整独立核验补写，不重跑模型'),ensure_ascii=False,indent=2))
    files=subprocess.check_output(['git','ls-files'],cwd=REPO,text=True).splitlines()
    sources={x:hashlib.sha256((REPO/x).read_bytes()).hexdigest() for x in files if (REPO/x).is_file()}
    (ROOT/'source-provenance.json').write_text(json.dumps(dict(base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),mkl_threading_layer='GNU',source_sha256=sources),indent=2))
    archive=ROOT.parent/'ist-stage2-results-20261213.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in ROOT.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.jsonl','.log','.csv','.patch'):
                tar.add(p,arcname=str(Path(ROOT.name)/p.relative_to(ROOT)))
        tar.add(ROOT.parent/'ist-stage2-cpu-regression.log',arcname='cpu-regression.log')
        for name in ['ist-stage2-fixed-20261213-r02-resume.log','ist-stage2-fixed-20261213-r02-runner.log','ist-stage2-postprocess.log']:
            tar.add(ROOT.parent/name,arcname='driver-logs/'+name)
        for p in REPO.glob('stage2_*.py'):tar.add(p,arcname='tools/'+p.name)
        for name in ['experiments/metric_runtime.py','experiments/profiling_runtime.py','tests/test_metric_hook.py','tests/test_profiling.py']:
            tar.add(REPO/name,arcname='fixed-source/'+name)
    value=hashlib.sha256(archive.read_bytes()).hexdigest()
    Path(str(archive)+'.sha256').write_text(value+'  '+archive.name+'\n')
    print(archive,archive.stat().st_size,value)

if __name__=='__main__':main()
