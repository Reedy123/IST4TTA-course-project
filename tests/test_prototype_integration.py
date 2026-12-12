"""抽取真实入口函数，用最小替身核对关闭等价与先传播后更新，不模拟GPU性能。"""
import ast,json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from experiments.class_prototypes import ClassPrototypes

class IntegrationTests(unittest.TestCase):
    """不导入CUDA入口，仅执行真实compute_pseudo_labels函数。"""
    def execute(self, filename, prototypes):
        """建立无真值输入的函数运行环境，并记录图历史节点。"""
        tree=ast.parse(Path(filename).read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_pseudo_labels');events=[]
        class Data:
            """只提供当前特征和原始预测，不提供真实标签。"""
            def set_pseudo_labels(self,**kwargs):events.append(len(kwargs['bank'][0]))
            def get_features(self):return [[1.,2.]]*6
            def get_soft_labels(self):return [[.99,.01]]*6
            def get_pseudo_labels(self):return [[1.,0.]]*6
        with tempfile.TemporaryDirectory() as tmp:
            opts=SimpleNamespace(history_mode='no-history',extend=2,batch_size=128,num_workers=2,repeat=1,capture_faiss=False,audit_faiss=False,save_path=tmp)
            env=dict(args=opts,prototype_bank=prototypes,memory_bank=SimpleNamespace(size=lambda:0),select_history=lambda *a:([],[]),robust_PLCA=object(),device='cpu',record_quality=lambda *a:None,os=os,np=np,json=json,admission=SimpleNamespace(step=0,update=lambda *a,**kw:None),dist=SimpleNamespace(barrier=lambda:None))
            exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),filename,'exec'),env)
            env['compute_pseudo_labels'](Data(),None,SimpleNamespace(eval=lambda:None),verbose=False)
        return events
    def test_disabled_equal_original(self):
        """关闭时真实入口对图历史读取行为一致。"""
        self.assertEqual(self.execute('online_final.py',None),self.execute('online_prototype.py',None))
    def test_cold_then_history(self):
        """本批只能读取前批原型，当前新增支持不得泄漏至本批图。"""
        bank=ClassPrototypes(2);self.assertEqual(self.execute('online_prototype.py',bank),[0]);self.assertEqual(self.execute('online_prototype.py',bank),[1])
if __name__=='__main__':unittest.main()
