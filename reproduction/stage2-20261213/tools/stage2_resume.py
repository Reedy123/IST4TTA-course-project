"""仅恢复已通过机制验收后的尾批和20组阶段，保留失败目录。"""
import json
import subprocess
import sys
import time
from pathlib import Path
import stage2_orchestrate as pipeline
from stage2_orchestrate import ROOT, REPO, DATA, PYTHON, monitored, validate_data


def main():
    """只跳过有完整审计证据的已通过阶段。"""
    smoke=ROOT/'smoke'
    assert (smoke/'mechanism-audit.json').is_file()
    assert '环境验证通过' in (ROOT/'environment.log').read_text()
    rows=json.loads((smoke/'commands.json').read_text())
    tail=ROOT/'tail-r02';tail.mkdir()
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
