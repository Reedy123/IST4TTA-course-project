"""仅供短程尾批验收：截取144张形成128加16尾批，不用于正式统计。"""
import runpy
import sys
from pathlib import Path
repo=Path(__file__).resolve().parent
sys.path.insert(0,str(repo))
import dataset
original=dataset.load_dataset

def limited(*args,**kwargs):
    """保持原加载器及样本内容，仅限制短测样本数。"""
    result=original(*args,**kwargs)
    result.data=result.data[:144]
    result.targets=result.targets[:144]
    return result

dataset.load_dataset=limited
entry_index=next(i for i,arg in enumerate(sys.argv[1:],1) if arg in ('online_prototype.py','online_metric.py'))
entry=sys.argv.pop(entry_index)
runpy.run_path(str(repo/entry),run_name='__main__')
