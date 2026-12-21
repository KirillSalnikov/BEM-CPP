import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from tmatrix_checkpoint_migration import physical_parameters


class MigrationTest(unittest.TestCase):
    def test_resident_options_do_not_change_physics_or_bypass_audits(self):
        from tmatrix_checkpoint_migration import identical_solver_parameters
        strict={'BEM_TMATRIX_STRICT_ASSET_DIGEST':'fixed'}
        old={'BEM_environment':strict}
        options=dict(strict,BEM_SECTOR_DGKS_PANEL32='1',BEM_TMATRIX_FFT_KEEP_DEVICE='1',
                     BEM_TMATRIX_FFT_TENSOR='tf32',BEM_TMATRIX_ORBIT_PACKET='1',
                     BEM_TMATRIX_GPU_ORBIT_ROWS='1',BEM_ORBIT_CUDA_TILE='192',
                     BEM_TMATRIX_HYBRID='1',BEM_TMATRIX_CPU_STRICT='0',
                     BEM_CIRCULANT_CPU_FFT='0',BEM_CPU_GPU_THREADS='12',BEM_CPU_SOLVER_THREADS='12')
        new={'BEM_environment':options}
        self.assertEqual(physical_parameters(old),physical_parameters(new))
        self.assertNotEqual(identical_solver_parameters(old),identical_solver_parameters(new))
        options['BEM_TMATRIX_STRICT_ASSET_DIGEST']='changed'
        self.assertNotEqual(physical_parameters(old),physical_parameters(new))

    def test_complete_packed_migration_and_rejected_operator_or_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);old=p/'old';new=p/'new'
            worker=p/'new_worker.py';worker.write_bytes((ROOT/'tests/c6_fake_worker.py').read_bytes()+b'\n# same fake operator, new solver build\n');worker.chmod(0o755)
            env={k:v for k,v in os.environ.items() if not k.startswith('BEM_')}
            env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(ROOT/'scripts'))
            base=[sys.executable,str(ROOT/'scripts/build_fmm_tmatrix.py'),'--shape','prism','--ka','1',
                  '--ri','1.3','--ref','1','--order','7','--tol','1e-6','--no-average',
                  '--c2-reuse','--c6-pack','--mirror-pack','--adaptive-tight-tol','5e-7']
            def run(out,extra=(),environment=env,success=True):
                r=subprocess.run(base+['--out',str(out)]+list(extra),cwd=ROOT,env=environment,text=True,
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
                self.assertEqual(r.returncode==0,success,r.stdout);return r
            run(old,['--worker-binary',str(ROOT/'tests/c6_fake_worker.py')])
            m=json.loads((old/'manifest.json').read_text());params=m['parameters']
            adaptive=old/'adaptive_tolerance'
            (adaptive/'prior.json').write_text(json.dumps(dict(signature=m['signature'],tight_from_degree=3)))
            (adaptive/'stale.json').write_text(json.dumps(dict(signature='different',tight_from_degree=1)))
            proof={'source_binary_digest':params['binary_digest'],
                   'target_binary_digest':hashlib.sha256(worker.read_bytes()).hexdigest(),
                   'physical_parameters_sha256':hashlib.sha256(json.dumps(physical_parameters(params),sort_keys=True).encode()+(old/'directions.bin').read_bytes()).hexdigest(),
                   'validated':True,'physical_source_hashes_before':{'operator':'unchanged'},
                   'physical_source_hashes_after':{'operator':'unchanged'},
                   'maximum_field_relative_difference':0.,'maximum_strict_residual':1e-12}
            proof_path=p/'proof.json';proof_path.write_text(json.dumps(proof))
            same_proof=dict(proof,target_binary_digest=params['binary_digest'],
                equivalence_kind='identical_worker_and_incident_inputs',identical_incident_fields=True,
                reuse_identical_solver_audits=True)
            same_path=p/'same_proof.json';same_path.write_text(json.dumps(same_proof))
            same_extra=['--worker-binary',str(ROOT/'tests/c6_fake_worker.py'),'--incident-prefetch',
                '--solver-restart-from',str(old),'--solver-restart-proof',str(same_path)]
            run(p/'same_worker',same_extra)
            same_report=json.loads((p/'same_worker/solver_migration.json').read_text())
            self.assertTrue(same_report['identical_solver_coded_audits_reused'])
            self.assertFalse(same_report['new_coded_audits_required'])
            self.assertEqual(json.loads((p/'same_worker/summary.json').read_text())['pairs_this_run'],[])
            np.testing.assert_array_equal(np.load(p/'same_worker/tmatrix.npy'),np.load(old/'tmatrix.npy'))
            bad=run(p/'different_solver_setting',same_extra,dict(env,BEM_HOST_GMRES_STRICT_INTERVAL='8'),False)
            self.assertIn('audit reuse requires identical',bad.stdout)
            bad=run(p/'different_restart_reuse',same_extra+['--restart','48'],env,False)
            self.assertIn('audit reuse requires identical',bad.stdout)
            extra=['--worker-binary',str(worker),'--solver-restart-from',str(old),'--solver-restart-proof',str(proof_path)]
            candidate=dict(env,BEM_TMATRIX_SECTOR_GMRES='1',BEM_TMATRIX_ORBIT_NODES='50',BEM_TMATRIX_SECTOR_RECYCLE_RANK='8',
                BEM_TMATRIX_VERTICAL_PRECONDITIONER='1',BEM_SECTOR_PROJECTED_FACTOR='.25',BEM_FMM_P2P_LOCAL_COORDINATES='1',
                BEM_CIRCULANT_OPPOSITE_WEIGHT='.5',BEM_CIRCULANT_OPPOSITE_MASK='3',BEM_SECTOR_FIRST_PASS_FACTOR='8',
                BEM_FMM_P2P_DS_THREADS='64',BEM_FMM_P2P_DS_LEAF_SPLIT='32',BEM_FMM_P2P_DS_FACTORED='1',
                BEM_TMATRIX_CHECKER_COMPARE='1',BEM_TMATRIX_COMPRESSED_FFT_WIRE_FP32='1',BEM_TMATRIX_NEAR_WARM_STEPS='1',
                BEM_SECTOR_RECYCLE_DGKS='1',BEM_SECTOR_RECYCLE_REFRESH='4',BEM_SECTOR_RECYCLE_FAST_UPDATE='1')
            extra+=['--restart','48']
            run(new,extra,candidate)
            report=json.loads((new/'solver_migration.json').read_text())
            self.assertGreater(report['copied_packets'],0)
            self.assertEqual(report['inherited_tight_from_degree'],3)
            policy=json.loads((new/'adaptive_tolerance/solver_migration_policy.json').read_text())
            self.assertTrue(policy['policy_only'])
            self.assertFalse(policy['remeasured'])
            self.assertNotIn('passed',policy)
            self.assertEqual(report['copied_columns'],len(m['modes']))
            np.testing.assert_array_equal(np.load(new/'tmatrix.npy'),np.load(old/'tmatrix.npy'))
            summary=json.loads((new/'summary.json').read_text())
            self.assertTrue(summary['c6_packing']['independent_reference_audits_complete'])
            self.assertTrue(summary['pairs_this_run'])
            self.assertTrue(all(row['rhs_kind']=='audit' for row in summary['pairs_this_run']))
            run(new,extra,candidate)  # idempotent migration and normal resume
            self.assertEqual(json.loads((new/'summary.json').read_text())['pairs_this_run'],[])
            result=run(p/'bad_geometry',extra+['--prism-aspect','1.4'],candidate,False)
            self.assertIn('changes the physical operator',result.stdout)
            result=run(p/'bad_quadrature',extra,dict(candidate,BEM_TMATRIX_DUFFY_ORDER='8'),False)
            self.assertIn('changes the physical operator',result.stdout)
            receipt=json.loads(next((old/'c6_batches').glob('*.json')).read_text())
            path=old/'columns'/f'{receipt["columns"][0]:06d}.npy';original=path.read_bytes()
            damaged=np.load(path);damaged[0]+=.1;np.save(path,damaged)
            result=run(p/'bad_data',extra,candidate,False)
            self.assertIn('checksum mismatch',result.stdout)
            path.write_bytes(original)
            proof['maximum_field_relative_difference']=.01;proof_path.write_text(json.dumps(proof))
            result=run(p/'bad_proof',extra,candidate,False)
            self.assertIn('validation proof',result.stdout)

    def test_changed_phase_encoding_requires_bound_independent_columns(self):
        from tmatrix_c6 import audit_packets
        from tmatrix_checkpoint_migration import digest,migrate
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=root/'standard';paired=root/'paired'
            base=[sys.executable,str(ROOT/'scripts/build_fmm_tmatrix.py'),'--shape','prism','--ka','1',
                  '--ri','1.3','--ref','1','--order','7','--tol','1e-6','--no-average','--c2-reuse','--c6-pack',
                  '--mirror-pack','--worker-binary',str(ROOT/'tests/c6_fake_worker.py')]
            env={k:v for k,v in os.environ.items() if not k.startswith('BEM_')}
            env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            for path,layout in ((old,'standard'),(paired,'paired')):
                subprocess.run(base+['--out',str(path)],env=dict(env,BEM_TMATRIX_PHASE_LAYOUT=layout),check=True,
                               stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=60)
            a,b=[json.loads((p/'manifest.json').read_text()) for p in (old,paired)]
            params=b['parameters'];modal=[tuple(m) for m in b['modes']]
            directions=np.fromfile(paired/'directions.bin',float).reshape(-1,3)
            required=[i for group in audit_packets(modal,7,True) for i in group];entries={}
            for i in required:
                f=paired/'columns'/f'{i:06d}.npy';status=json.loads(f.with_suffix('.json').read_text())['status']
                entries[str(i)]=dict(file=str(f.relative_to(root)),sha256=digest(f),source_sha256=digest(old/'columns'/f.name),
                                     strict_residual_x=status['strict_residual_x'],strict_residual_y=status['strict_residual_y'])
            data=dict(source_binary_digest=a['parameters']['binary_digest'],target_binary_digest=params['binary_digest'],
                      physical_parameters_sha256=hashlib.sha256(json.dumps(physical_parameters(params),sort_keys=True).encode()+directions.tobytes()).hexdigest(),
                      validated=True,physical_source_hashes_before={'fixture':'same'},physical_source_hashes_after={'fixture':'same'},
                      maximum_strict_residual=1e-12,maximum_field_relative_difference=0.)
            proof=root/'proof.json';destination=root/'migrated';destination.mkdir()
            def attempt():
                proof.write_text(json.dumps(data))
                return migrate(old,destination,params,directions,modal,1e-6,b['signature'],proof)
            with self.assertRaisesRegex(ValueError,'matched source and target'):attempt()
            evidence=dict(source_signature=a['signature'],target_signature=b['signature'],columns=entries)
            data['incident_encoding_validation']=evidence
            key=next(iter(entries));record=entries.pop(key)
            with self.assertRaisesRegex(ValueError,'incomplete independent'):attempt()
            entries[key]=record
            record['sha256']='wrong'
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):attempt()
            record['sha256']=digest(root/record['file'])
            record['strict_residual_y']=float('nan')
            with self.assertRaisesRegex(ValueError,'residual bound'):attempt()
            record['strict_residual_y']=0.
            report=attempt()
            self.assertTrue(report['new_coded_audits_required'])
            self.assertEqual(report['copied_columns'],len(modal))
            r=json.loads(next((destination/'c6_batches').glob('*.json')).read_text())
            self.assertEqual((r['measured_source_signature'],r['measured_phase_layout']),(a['signature'],'standard'))
            self.assertEqual(attempt(),report)


if __name__=='__main__':unittest.main()
