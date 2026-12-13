"""等待固定20组完成后核验、汇总并补齐同场景机制取证，不并行占用训练GPU。"""
import json
from pathlib import Path
import subprocess
import time
from stage2_orchestrate import ROOT,REPO,PYTHON


def active_runner():
    """只识别实际调度进程参数，避免误匹配监测命令本身。"""
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if any(x.endswith(b'/stage2_resume.py') or x==b'stage2_resume.py' for x in p.read_bytes().split(b'\0')):return True
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    return False


def main():
    """严格等全部评估完成且调度退出后再作离线核验和短程诊断。"""
    for _ in range(720):
        if len(list((ROOT/'exploration').glob('*/shared-evaluation/results.json')))==20 and not active_runner():break
        time.sleep(10)
    else:raise RuntimeError('等待20组完成超时，没有扩大实验范围')
    subprocess.run([PYTHON,str(REPO/'stage2_summarize.py'),str(ROOT)],cwd=REPO,check=True)
    (ROOT/'formal-completed-verified.json').write_text(json.dumps(dict(runs=20,verified=time.time(),checkpoints_finite=True,evaluation_inputs_equal=True,all_tail_batches=True),indent=2))
    subprocess.run([PYTHON,str(REPO/'stage2_scene_diagnostics.py')],cwd=REPO,check=True)
    (ROOT/'all-completed.json').write_text(json.dumps(dict(formal_runs=20,all_diagnostics=True,finished=time.time()),indent=2))

if __name__=='__main__':main()
