import unittest
import numpy as np
from policy_v4 import ce_weights,diagnose,momentum_value
from run_v4 import train_cmd
from pathlib import Path
class Policy(unittest.TestCase):
    def test_weight(self):
        p=np.array([[.95,.05],[.7,.3],[.1,.9]])
        q=np.array([[0,1],[0,1],[0,1]])
        np.testing.assert_allclose(ce_weights(p,q),[.24,.44,1])
    def test_order(self):
        self.assertAlmostEqual(momentum_value(1),.85)
        self.assertAlmostEqual(momentum_value(0),.99)
        self.assertGreater(momentum_value(.3),momentum_value(.8))
    def test_tail(self):
        p=np.tile([1.,0.],(16*8,1))
        self.assertEqual(diagnose(p,p)['reliability'],1)
        self.assertEqual(diagnose(p,p[:,::-1])['conflict_rate'],1)
    def test_invalid(self):
        p=np.zeros((16,10))
        with self.assertRaises(ValueError):diagnose(p,p)
    def test_cmd(self):
        cmd=train_cmd(Path('example'),'fog','both')
        for flag,value in [('--seed','42'),('--corruption','fog'),('--variant','both'),('--mode','Ours')]:
            self.assertEqual(cmd[cmd.index(flag)+1],value)
        self.assertIn('--standalone',cmd)
        self.assertNotIn('--master_port',cmd)
    def test_tensor(self):
        try: import torch
        except ImportError:self.skipTest('No torch')
        soft=torch.tensor([[.95,.05],[.7,.3]])
        q=torch.tensor([[0.,1.],[1.,0.]])
        logits=torch.zeros_like(q,requires_grad=True)
        ce=-(q*logits.log_softmax(-1)).sum(-1)
        (ce*ce_weights(soft,q)).mean().backward()
        torch.testing.assert_close(logits.grad,torch.tensor([[.06,-.06],[-.25,.25]]))
if __name__=='__main__':unittest.main()
