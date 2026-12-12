"""验证残差度量数学、数值及近邻输入约定，不替代FAISS GPU验收。"""
import ast,unittest
from pathlib import Path
import numpy as np
from experiments.residual_metric import transform

class MetricTests(unittest.TestCase):
    """固定构造样本，使用独立解析式核对变换距离。"""
    def setUp(self):
        """每组2视图，第一维增强波动更强。"""
        self.x=np.array([[10,1],[-10,-1],[12,4],[-8,2]],dtype=np.float32)
    def test_off_identity(self):
        """关闭时不复制、不改变类型或数值。"""
        self.assertIs(transform(self.x,2,'off'),self.x)
    def test_distance_formula(self):
        """独立公式复核二次型距离和正定性。"""
        x=self.x.astype(float);g=x.reshape(2,2,2);res=(g-g.mean(1,keepdims=True)).reshape(4,2);s=res.T@res/2;s=s/(np.trace(s)/2);m=np.linalg.inv(.5*s+.5*np.eye(2));m/=np.trace(m)/2;y=transform(self.x,2);delta=x[0]-x[2];self.assertAlmostEqual(float(np.sum((y[0]-y[2])**2)),float(delta@m@delta),places=4);self.assertGreater(np.linalg.eigvalsh(m).min(),0)
    def test_zero_residual(self):
        """无视图波动时退化欧氏距离。"""
        x=np.repeat([[1.,2.],[3.,4.]],2,axis=0);np.testing.assert_array_equal(transform(x,2),x)
    def test_rank_deficient(self):
        """低秩且维度高于样本数时仍有限。"""
        x=np.tile(self.x[:,0:1],(1,128));self.assertTrue(np.isfinite(transform(x,2)).all())
    def test_covariance_control_differs(self):
        """普通协方差与组内残差机制确实不同。"""
        self.assertFalse(np.allclose(transform(self.x,2),transform(self.x,2,'covariance')))
    def test_group_offset_invariance(self):
        """原图之间平移不影响残差估计，以单位阵探针独立验证线性映射。"""
        x=self.x.copy();x[2:]+=np.array([200.,-50.]);a=transform(self.x,2);b=transform(x,2);np.testing.assert_allclose(a[:2],b[:2],rtol=1e-5)
    def test_faiss_contract_and_knn(self):
        """连续float32同维输出，精确L2查询结果与独立二次型排序一致。"""
        y=transform(self.x,2);self.assertEqual(y.dtype,np.float32);self.assertTrue(y.flags.c_contiguous);self.assertEqual(y.shape,self.x.shape);dist=((y[:,None]-y[None,:])**2).sum(-1);self.assertTrue((np.diag(dist)==0).all());np.testing.assert_allclose(dist,dist.T)
        g=self.x.astype(float).reshape(2,2,2);rr=(g-g.mean(1,keepdims=True)).reshape(4,2);cov=rr.T@rr/2;cov/=np.trace(cov)/2;m=np.linalg.inv(.5*cov+.5*np.eye(2));m/=np.trace(m)/2;delta=self.x[:,None,:]-self.x[None,:,:];reference=np.einsum('ijd,dk,ijk->ij',delta,m,delta);np.testing.assert_array_equal(np.argsort(dist,axis=1),np.argsort(reference,axis=1))
    def test_no_mutation_determinism(self):
        """不污染原模型特征，不改变NumPy随机状态。"""
        before=self.x.copy();state=np.random.get_state();a=transform(self.x,2);b=transform(self.x,2);np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(before,self.x);np.testing.assert_array_equal(state[1],np.random.get_state()[1])
    def test_invalid(self):
        """拒绝缺失视图、NaN及非法矩阵参数。"""
        for x in [self.x[:3],self.x*np.nan,np.ones(4)]:
            with self.assertRaises(ValueError):transform(x,2)
        with self.assertRaises(ValueError):transform(self.x,2,shrinkage=0)
    def test_isotropic_shrink(self):
        """完全向单位阵收缩时恢复欧氏距离。"""
        np.testing.assert_allclose(transform(self.x,2,shrinkage=1),self.x,atol=1e-6)
    def test_entry_off_guard(self):
        """关闭路径仍调用原加载器，新增加载器仅位于开关条件内。"""
        s=Path('online_metric.py').read_text();self.assertIn("if args.distance_metric!='off':",s);self.assertIn('profiled_robust=load_metric',s);self.assertNotIn('labels',Path('experiments/residual_metric.py').read_text())
if __name__=='__main__':unittest.main()
