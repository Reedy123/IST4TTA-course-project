"""在原FAISS透明包装之后，仅注入一次搜索特征变换，保留传播及资源复用。"""
import ast
from pathlib import Path
from .faiss_runtime import ReplaceCalls, FaissRuntime
from .profiled_plca import instrument_tree
from .profiling_runtime import profiler, timed_cg
from .residual_metric import transform

def load_metric(path, faiss_mode, mode, views, capture=False, audit=False):
    """仅PLCA局部X改变；原dataset.features、分类概率及损失保持原样。"""
    path=Path(path);tree=ReplaceCalls().visit(instrument_tree(path.read_text()))
    plca=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='PLCA')
    # 计时包装会嵌套with，递归定位赋值所在的语句列表。
    matches=[]
    for parent in ast.walk(plca):
        for _, body in ast.iter_fields(parent):
            if isinstance(body,list):
                for i,node in enumerate(body):
                    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='X' for t in node.targets):
                        matches.append((body,i,node))
    if len(matches)!=1:raise RuntimeError('原PLCA特征接口变化')
    body,position,assignment=matches[0]
    expected=ast.parse("X = features.astype('float32')").body[0]
    if ast.dump(assignment.value)!=ast.dump(expected.value):
        raise RuntimeError('原PLCA特征初始化表达式变化')
    body.insert(position+1,ast.parse('X = metric_transform(X)').body[0])
    # 与原load_faiss_profiled一致，正常模式仍记录FAISS整块。
    for n in ast.walk(tree):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='stage' and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=='faiss':
            for k in n.keywords:
                if k.arg=='force':k.value=ast.Constant(True)
    def metric_transform(x):
        """统计开销保留在完整适应计时内，无额外前向。"""
        return transform(x,views,mode)
    ns=dict(__name__='utils.metric_profiled',__package__='utils',__file__=str(path),prof=profiler,timed_cg=timed_cg,runtime=FaissRuntime(faiss_mode,capture,audit),metric_transform=metric_transform)
    exec(compile(ast.fix_missing_locations(tree),str(path)+'[metric]', 'exec'),ns)
    return ns['robust_PLCA']
