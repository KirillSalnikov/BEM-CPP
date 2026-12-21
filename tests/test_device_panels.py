"""The fixed transfer layout must not change any frequency, rank or scale."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bounded_spectral_storage import StreamedSpectralBlock, SharedStreamBuffers


class DevicePanelTests(unittest.TestCase):
    def make_panel(self):
        block = StreamedSpectralBlock.__new__(StreamedSpectralBlock)
        block.device = 'cpu'
        block.nf, block.batch = 11, 3
        block.bytes = 0
        block.half, block.half_matrix = True, False
        block.direct_panels = False
        block.transverse = None
        gen = torch.Generator().manual_seed(807)
        batches = []
        for n, rank in ((3, 5), (3, 5), (3, 3), (2, 3)):
            batches.append([torch.randn(n, 9, rank, 2, dtype=torch.float16, generator=gen),
                            torch.randn(n, rank, 8, 2, dtype=torch.float16, generator=gen),
                            torch.randn(n, 1, 1, generator=gen)])
        block.pinned_batches = batches
        block.transfer_bytes = block.host_bytes = sum(x.nbytes for batch in batches for x in batch)
        return block

    def test_equal_ranks_merge_tail_and_scaling(self):
        block = self.make_panel()
        src = block.pinned_batches
        total = block.transfer_bytes
        with patch('torch.cuda.current_stream') as stream:
            self.assertEqual(block.keep_on_device(), total)
            stream.return_value.synchronize.assert_called_once()
        self.assertEqual((block.bytes,block.transfer_bytes,block.host_bytes), (total,0,0))
        self.assertEqual([(i,start,n) for i,start,n,_ in block.resident], [(0,0,6),(2,6,5)])
        self.assertIsNone(block.pinned_batches)
        for nrhs in (1, 6, 12):
            x = torch.randn(11,8,nrhs,dtype=torch.complex64)
            ref = torch.cat([torch.view_as_complex(a.float()) @
                             (torch.view_as_complex(b.float()) @ x[i*3:i*3+len(a)]) * scale
                             for i,(a,b,scale) in enumerate(src)])
            torch.testing.assert_close(block(x,9),ref)
        with self.assertRaises(ValueError):
            block.keep_on_device()
        with self.assertRaises(ValueError):
            block(x[:-1],9)

    def test_interpolation_boundaries_and_transfer_codec(self):
        block = self.make_panel()
        block.transverse = (object(),object())
        block.compact_panels = [False, True, True, False]
        self.assertFalse(block._compatible_panels(0,1))
        self.assertFalse(block._compatible_panels(1,2))
        block.factor_transport = object()
        with self.assertRaises(ValueError):
            block.keep_on_device()

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device required')
    def test_device_matches_streamed(self):
        rng=np.random.default_rng(625)
        arrays=[rng.normal(size=s).astype(t) for s,t in
                [((11,9,5,2),'f2'),((11,5,8,2),'f2'),((11,1,1),'f4')]]
        pool=SharedStreamBuffers('cuda')
        streamed,resident=[StreamedSpectralBlock(arrays,device='cuda',batch=3,half=True,pool=pool)
                           for _ in range(2)]
        for block in (streamed,resident):
            block.set_batch_ranks([5,5,3,3])
            block.pin_coefficients()
        resident.keep_on_device()
        for h in (1,6,12):
            x=torch.randn(11,8,h,device='cuda',dtype=torch.complex64)
            torch.testing.assert_close(resident(x,9),streamed(x,9),atol=2e-6,rtol=2e-6)


if __name__ == '__main__':
    unittest.main()
