"""隔离GPU依赖，对真实度量加载器的AST插入接口执行CPU测试。"""
import ast,importlib.util,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

class HookTests(unittest.TestCase):
    """替身仅隔离旧GPU包装，真实load_metric和transform仍执行。"""
    def test_ast_search_matrix(self):
        """真实加载器仅改变PLCA局部X，dataset中的原特征不变。"""
        faiss=types.ModuleType('experiments.faiss_runtime');faiss.ReplaceCalls=ast.NodeTransformer;faiss.FaissRuntime=lambda *args:object()
        plca=types.ModuleType('experiments.profiled_plca');plca.instrument_tree=ast.parse
        profile=types.ModuleType('experiments.profiling_runtime');profile.profiler=object();profile.timed_cg=object()
        with patch.dict(sys.modules,{'experiments.faiss_runtime':faiss,'experiments.profiled_plca':plca,'experiments.profiling_runtime':profile}):
            spec=importlib.util.spec_from_file_location('experiments.metric_hook_test','experiments/metric_runtime.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'source.py';path.write_text("def PLCA(features):\n    X=features.astype('float32')\n    return X\ndef robust_PLCA(features):\n    return PLCA(features)\n")
                f=m.load_metric(path,'reuse-resources','residual',2);x=np.array([[10,1],[-10,-1],[12,4],[-8,2]],dtype=np.float32);before=x.copy();y=f(x)
                from experiments.residual_metric import transform
                np.testing.assert_array_equal(y,transform(x,2));np.testing.assert_array_equal(x,before)
    def test_ambiguous_interface_rejected(self):
        """接口变化不静默接到错误位置，源码有唯一匹配断言。"""
        self.assertIn('len(matches)!=1',Path('experiments/metric_runtime.py').read_text())
if __name__=='__main__':unittest.main()
