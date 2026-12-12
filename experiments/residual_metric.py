"""仅使用当前无标签多视图特征估计收缩度量，不修改模型输出或存储特征。"""
import numpy as np

def transform(features, views=8, mode='residual', shrinkage=.5, floor=.1, ceiling=10.):
    """返回FAISS可用float32连续特征；off严格原对象返回，不消耗随机数。"""
    if mode=='off':return features
    if mode not in ('residual','covariance'):raise ValueError('未知度量')
    x=np.asarray(features)
    if x.ndim!=2 or len(x)<2 or views<2 or len(x)%views or not np.isfinite(x).all():raise ValueError('特征或视图维度非法')
    if not 0<shrinkage<=1 or not 0<floor<=1<=ceiling:raise ValueError('收缩参数非法')
    n,d=x.shape;z=x.astype(np.float64)
    if mode=='residual':
        g=z.reshape(-1,views,d);res=(g-g.mean(1,keepdims=True)).reshape(n,d);den=n-n//views
    else:res=z-z.mean(0);den=n-1
    cov=res.T@res/den;scale=np.trace(cov)/d
    if not np.isfinite(scale):raise ValueError('协方差溢出')
    if scale<=np.finfo(np.float64).eps:return np.ascontiguousarray(x,dtype=np.float32)
    c=(1-shrinkage)*cov/scale+shrinkage*np.eye(d)
    eigen,q=np.linalg.eigh((c+c.T)/2);eigen=np.clip(eigen,floor,ceiling)
    metric=(q*(1/eigen))@q.T;metric/=np.trace(metric)/d
    # 对称平方根使行向量变换满足||xiT-xjT||²=(xi-xj)M(xi-xj)ᵀ。
    values,basis=np.linalg.eigh(metric);t=(basis*np.sqrt(np.maximum(values,0)))@basis.T
    result=np.ascontiguousarray(z@t,dtype=np.float32)
    if not np.isfinite(result).all():raise ValueError('变换结果非有限')
    return result
