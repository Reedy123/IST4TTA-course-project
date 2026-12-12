"""验证原型的因果性、筛选、数值边界和独立实验隔离，不替代GPU实验。"""
import unittest
import numpy as np
from experiments.class_prototypes import ClassPrototypes

class PrototypeTests(unittest.TestCase):
    """使用可手算的两类多视图样本检验状态变化。"""
    def data(self):
        """返回三个原样本，每个两视图。"""
        return np.array([[1,2]]*6,dtype=np.float32),np.array([[.99,.01]]*6)
    def test_cold_and_snapshot_copy(self):
        """冷启动为空，副本写入不改变内部状态。"""
        m=ClassPrototypes(2);self.assertEqual(m.snapshot(),([],[]));x,p=self.data();m.update(x,p,2);a,b=m.snapshot();np.testing.assert_allclose(a[0],[1,2]);a[0][:]=0;np.testing.assert_allclose(m.snapshot()[0][0],[1,2]);np.testing.assert_array_equal(b[0],[1,0])
    def test_minimum_and_groups_not_views(self):
        """两个样本不能因有多视图就超过支持度阈值。"""
        m=ClassPrototypes(2);x,p=self.data();m.update(x[:4],p[:4],2);self.assertEqual(len(m.snapshot()[0]),0);m.update(x[:2],p[:2],2);self.assertEqual(len(m.snapshot()[0]),1)
    def test_confidence_reject(self):
        """低置信度不进入原型。"""
        m=ClassPrototypes(2);x,p=self.data();self.assertEqual(m.update(x,np.full_like(p,.5),2),0)
    def test_agreement_reject(self):
        """高平均置信度但视图分歧过大仍拒绝。"""
        m=ClassPrototypes(2,confidence=.4,agreement=.75);x,p=self.data();p[::2]=[.01,.99];self.assertEqual(m.update(x,p,2),0)
    def test_ema_and_missing_class(self):
        """只更新出现类别，EMA数值可手算。"""
        m=ClassPrototypes(2);x,p=self.data();m.update(x,p,2);m.update(x*3,p,2);np.testing.assert_allclose(m.snapshot()[0][0],[1.2,2.4]);self.assertEqual(m.stats()['covered_classes'],1)
    def test_reset_independence(self):
        """新实验不能继承旧状态。"""
        m=ClassPrototypes(2);x,p=self.data();m.update(x,p,2);m.reset();self.assertEqual(m.snapshot(),([],[]));self.assertEqual(ClassPrototypes(2).stats()['accepted_groups'],0)
    def test_invalid_and_nonfinite(self):
        """拒绝错误维度、NaN与非法概率。"""
        x,p=self.data()
        for xx,pp,v in [(x[:5],p[:5],2),(x,p[:,:1],2),(x*np.nan,p,2),(x,p*2,2),(x,p,0)]:
            with self.assertRaises(ValueError):ClassPrototypes(2).update(xx,pp,v)
    def test_dimension_drift(self):
        """跨批次特征维度变化应明确报错。"""
        m=ClassPrototypes(2);x,p=self.data();m.update(x,p,2)
        with self.assertRaises(ValueError):m.update(np.ones((6,3)),p,2)
    def test_causality_and_node_bound(self):
        """快照严格早于本批更新且节点数不超过类别数。"""
        m=ClassPrototypes(2);x,p=self.data();previous=m.snapshot();m.update(x,p,2);self.assertEqual(previous,([],[]));self.assertLessEqual(len(m.snapshot()[0]),2)
if __name__=='__main__':unittest.main()
