"""The installed R1 and opt-in candidate need independently bound executable arms."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('qualification',root/'bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

class BindingTest(unittest.TestCase):
    def test_installed_and_candidate_bindings_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            old,new = (Path(directory)/n for n in ('installed','candidate'))
            old.write_bytes(b'CPU fixture old');new.write_bytes(b'CPU fixture new')
            default = q.arm_binary(new,'1'*40,{})
            explicit = q.arm_binary(new,'1'*40,{'binary':str(old),'source_commit':'2'*40,'elf_sha256':q.sha(old)})
            self.assertEqual(default['binary'],str(new));self.assertEqual(explicit['binary'],str(old))
            self.assertNotEqual(default['elf_sha256'],explicit['elf_sha256'])
            self.assertEqual(explicit['source_commit'],'2'*40)

    def test_partial_or_changed_binary_binding_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'binary';p.write_bytes(b'CPU only')
            arm={'binary':str(p),'source_commit':'1'*40,'elf_sha256':q.sha(p)}
            for missing in tuple(arm):
                with self.assertRaisesRegex(RuntimeError,'together'):
                    q.arm_binary(p,'2'*40,{k:v for k,v in arm.items() if k!=missing})
            p.write_bytes(b'changed bytes')
            with self.assertRaisesRegex(RuntimeError,'ELF identity'):
                q.arm_binary(p,'2'*40,arm)

    def test_future_capture_and_logging_controls_are_not_clean_timings(self):
        q.clean_environment({'STRATA_MMQ_QWEN4_BUCKET':'1','STRATA_QWEN4_MTP_PREFILL8':'1','STRATA_GDN_PP':'2'})
        for name in ('STRATA_QSA_NEW_CAPTURE_DIR','STRATA_MTP_PREFILL_PROFILE','ROCBLAS_LAYER','TENSILE_DB','HIP_LAUNCH_BLOCKING'):
            with self.assertRaisesRegex(RuntimeError,'diagnostic env'):
                q.clean_environment({name:'0'})

if __name__=='__main__':unittest.main()
