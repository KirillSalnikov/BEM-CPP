"""Cross-check thin products on non-aligned ranks and small RHS magnitudes."""
import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0]>=8,
                     'requires CUDA compute capability 8.0')
class TensorPanelTests(unittest.TestCase):
    def test_irregular_shapes_and_small_rhs(self):
        from spectral_tensor_panels import product
        rng=torch.Generator(device='cuda').manual_seed(60611)
        for h in (6,12):
            for m,k in ((7,19),(31,513),(2049,56)):
                a=torch.randn((3,m,k,2),dtype=torch.float16,device='cuda',generator=rng)
                b=torch.randn((3,k,h),dtype=torch.complex64,device='cuda',generator=rng)
                for scale in (1.,2.**-60):
                    x=b*scale
                    ref=torch.view_as_complex(a.double()) @ x.to(torch.complex128)
                    for tf32 in (False,True):
                        y=product(a,x,tf32)
                        self.assertEqual(y.shape,ref.shape)
                        self.assertLess(float((ref-y).norm()/ref.norm()),3.e-6)
                    self.assertTrue(torch.equal(product(a,x*0.),torch.zeros_like(x[:,:1]).expand(-1,m,-1)))

    def test_reject_unsupported_shape(self):
        from spectral_tensor_panels import product
        a=torch.zeros(1,8,16,2,dtype=torch.float16,device='cuda')
        b=torch.zeros(1,16,4,dtype=torch.complex64,device='cuda')
        with self.assertRaises(ValueError):
            product(a,b)


if __name__=='__main__':
    unittest.main()
