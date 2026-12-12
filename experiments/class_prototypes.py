"""因果类别原型：仅压缩已完成批次，不接收真实标签或未来特征。"""
import numpy as np


class ClassPrototypes:
    """每类一个原始特征空间均值，保持IST的L2图距离口径。"""
    def __init__(self, classes, confidence=.9, agreement=.75, momentum=.9, minimum=3):
        """每次实验实例化空状态，参数固定且有限。"""
        if classes<2 or not 0<=confidence<=1 or not 0<=agreement<=1 or not 0<=momentum<1 or minimum<1:
            raise ValueError('非法原型参数')
        self.classes=classes;self.confidence=confidence;self.agreement=agreement
        self.momentum=momentum;self.minimum=minimum;self.reset()

    def reset(self):
        """完全清除实验间状态，不初始化源数据原型。"""
        self.centers={};self.counts=np.zeros(self.classes,dtype=np.int64);self.dimension=None

    def snapshot(self):
        """返回独立副本，至多C个节点，标签为其预测类别的一热向量。"""
        keys=[k for k in sorted(self.centers) if self.counts[k]>=self.minimum]
        return ([self.centers[k].copy() for k in keys],
                [np.eye(self.classes,dtype=np.float32)[k] for k in keys])

    def update(self, features, probabilities, views):
        """按原数据的连续多视图分组，以原始预测筛选，每个原样本只计一次。"""
        x=np.asarray(features,dtype=np.float32);p=np.asarray(probabilities,dtype=np.float32)
        if views<1 or x.ndim!=2 or p.ndim!=2 or p.shape!=(len(x),self.classes) or len(x)%views:
            raise ValueError('特征、概率或视图维度错误')
        if self.dimension is not None and self.dimension!=x.shape[1]:raise ValueError('特征维度跨批变化')
        if not np.isfinite(x).all() or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-4):
            raise ValueError('非有限值或非法概率')
        self.dimension=x.shape[1]
        if not len(x):return 0
        groups=x.reshape(-1,views,x.shape[1]);probs=p.reshape(-1,views,self.classes)
        mean=probs.mean(1);labels=mean.argmax(1)
        agree=(probs.argmax(2)==labels[:,None]).mean(1)
        keep=(mean.max(1)>=self.confidence)&(agree>=self.agreement)
        for c in np.unique(labels[keep]):
            selected=groups[keep&(labels==c)].mean(1);n=len(selected);mu=selected.mean(0)
            old=int(self.counts[c]);self.counts[c]+=n
            if c not in self.centers:self.centers[c]=mu.copy()
            elif old<self.minimum:self.centers[c]=(self.centers[c]*old+mu*n)/(old+n)
            else:self.centers[c]=self.momentum*self.centers[c]+(1-self.momentum)*mu
        return int(keep.sum())

    def stats(self):
        """仅记录覆盖和样本支持度，无真值参与。"""
        return dict(covered_classes=len(self.snapshot()[0]),accepted_groups=int(self.counts.sum()),counts=self.counts.tolist())
