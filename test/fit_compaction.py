"""Synthetic CPU ledger/storage acceptance. No model fits, exports or GPU work.

Run with: python3 -B -m unittest discover -s test -p 'fit_compaction.py'
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_fits import (SELECTION_WARNING, admitted_draws, compact_fit_traces,
                      finalize_fit_diagnostics, fit_ledger, register_fit_consumer,
                      run_fits, sample_fits)
from rkm_diagnostics import diagnose_retained
from rkm_storage import (CompactedTraceError, Store, atomic_json, canonical,
                         digest, file_digest, output_lock)
from rkm_trace import posterior_blocks, retained_trace


class CompactionTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.output = self.directory / "fits"
        self.root = Store(self.output)
        self.group = digest(b"synthetic group")
        self.store = Store(self.output / self.group)
        self.ids = ["success", "failed"]
        self.refs = self.store.write_round((i, self.block(n)) for n, i in enumerate(self.ids))
        outcomes = [dict(status="admitted", restarts=0, retained_draws=2),
                    dict(status="stuck_divergence", restarts=0, retained_draws=2)]
        self.fits = {i: dict(traces=[self.refs[i]], outcomes=deepcopy(outcomes),
                            diagnostics=dict(status="disagree", max_rhat=1.5, rhat_threshold=1.02,
                                             min_bulk_ess=None, min_tail_ess=None,
                                             worst=dict(max_rhat=dict(coordinate="x")), finite=False, selection_warning=SELECTION_WARNING))
                     for i in self.ids}
        self.fits["failed"]["outcomes"][0]["status"] = "stuck_mixing"
        identity = dict(bundle=dict(settings=dict(min_completed=1), source="model-source-sha"),
                        jobs=[dict(fit_id=i, seed=n, inputs=digest(i.encode()))
                              for n, i in enumerate(self.ids)])
        self.identity_hash = digest(canonical(identity))
        self.carry = self.store.write_arrays(dict(adaptation=np.arange(3.0)))
        self.manifest = dict(identity_hash=self.identity_hash, ids=self.ids, fits=self.fits,
                             coordinates=["x"], complete=True, sampled=True, timing={},
                             checkpoint=dict(block=self.carry, schema={}), rhat_threshold=1.02)
        self.store.commit(self.manifest)
        self.root.commit(dict(identity=identity, identity_hash=self.identity_hash,
                              selection_warning=SELECTION_WARNING,
                              attempts={i: dict(status="pending", group=self.group) for i in self.ids}))
        # Retained evidence is deliberately outside the fit root.
        self.checkpoint = self.artifact("generation.json", b'{"schema":2,"complete":true}')
        self.summary = self.artifact("summary.json", canonical(self.fits))
        self.valid = True
        self.validations = []

    def block(self, offset):
        return dict(draws=np.arange(4.0).reshape(2, 1, 2) + offset,
                    log_density=np.zeros((2, 2)), count=[2, 2], start=[0, 0],
                    epoch=[0, 0], divergent=np.zeros((2, 2), dtype=bool))

    def artifact(self, name, data):
        path = self.directory / name
        path.write_bytes(data)
        return dict(path=str(path), sha256=file_digest(path))

    def validate(self, fit_id, consumer, receipt):
        self.validations.append((fit_id, consumer, deepcopy(receipt)))
        self.assertEqual(receipt, dict(checkpoint=self.checkpoint, outputs=[self.summary]))
        # A consumer enforces its own schema/current-checkpoint semantics.
        return self.valid and json.loads(Path(receipt["checkpoint"]["path"]).read_text())["schema"] == 2

    def register(self, consumer="study", ids=None):
        return register_fit_consumer(self.output, consumer, self.ids if ids is None else ids)

    def release(self, consumer="study", ids=None, **kw):
        args = dict(consumer=consumer, fit_ids=self.ids if ids is None else ids,
                    checkpoint=self.checkpoint, outputs=[self.summary], validate=self.validate)
        args.update(kw)
        return compact_fit_traces(self.output, **args)

    def collect(self):
        return compact_fit_traces(self.output, validate=self.validate)

    def raw_path(self):
        return self.store.directory / self.refs["success"]["file"]

    def test_complete_repeated_compaction_preserves_provenance(self):
        before = (self.store.directory / "manifest.json").read_bytes()
        original = fit_ledger(self.output)
        self.register()
        size = self.raw_path().stat().st_size
        result = self.release()
        self.assertEqual(len(result["removed"]), 1)
        self.assertEqual(result["removed_bytes"], size)
        self.assertFalse(self.raw_path().exists())
        self.assertEqual((self.store.directory / "manifest.json").read_bytes(), before)
        self.assertEqual(self.store.read_arrays(self.carry)["adaptation"].tolist(), [0., 1., 2.])
        ledger = fit_ledger(self.output)
        self.assertEqual(ledger["identity"], original["identity"])
        self.assertEqual(ledger["selection_warning"], SELECTION_WARNING)
        for i in self.ids:
            self.assertEqual(ledger["attempts"][i]["diagnostics"], original["attempts"][i]["diagnostics"])
            self.assertEqual(ledger["attempts"][i]["status"], original["attempts"][i]["status"])
            self.assertEqual(ledger["attempts"][i]["trace_disposition"], "compacted")
            self.assertTrue(ledger["attempts"][i]["recompute_required"])
        journal = self.store.compaction()
        self.assertEqual(journal["manifest_sha256"], digest(before))
        self.assertEqual(journal["files"][self.refs["success"]["file"]]["bytes"], size)
        self.assertEqual(self.collect()["removed_bytes"], 0)
        self.assertEqual(self.release()["removed"], [])
        self.register()  # Known membership remains idempotent after removal.

    def test_every_consumer_and_every_shared_fit_must_release(self):
        self.register()
        self.register("other", ["failed"])
        self.assertFalse(self.release(ids=["success"])["removed"])
        self.assertFalse(self.release(ids=["failed"])["removed"])
        self.assertTrue(self.raw_path().exists())
        self.assertEqual(len(self.release("other", ["failed"])["removed"]), 1)

    def test_unregistered_fit_and_late_registration(self):
        self.register(ids=["success"])
        self.assertFalse(self.release(ids=["success"])["removed"])
        with self.assertRaisesRegex(ValueError, "membership"):
            self.register(ids=["failed"])
        with self.assertRaisesRegex(ValueError, "first release"):
            self.register("new", ["success"])
        self.assertTrue(self.raw_path().exists())

    def test_no_registration_is_no_permission(self):
        self.assertFalse(self.collect()["removed"])
        with self.assertRaisesRegex(ValueError, "not registered"):
            self.release()
        self.assertTrue(self.raw_path().exists())

    def test_mixed_complete_incomplete_shared_file(self):
        self.manifest.update(complete=False, sampled=False)
        self.store.commit(self.manifest)
        ledger = self.root.manifest()
        ledger["attempts"]["success"].update(status="complete", quorum=dict(admitted=1, required=1))
        self.root.commit(ledger)
        self.register()
        self.assertFalse(self.release(ids=["success"])["removed"])
        with self.assertRaisesRegex(ValueError, "not finalized"):
            self.release(ids=["failed"])
        self.assertTrue(self.raw_path().exists())

    def test_terminal_status_does_not_replace_missing_diagnostics(self):
        self.register()
        self.manifest["fits"]["success"]["diagnostics"] = None
        self.store.commit(self.manifest)
        with self.assertRaisesRegex(ValueError, "lacks finalized"):
            self.release()
        self.assertTrue(self.raw_path().exists())
        self.assertIsNone(self.store.compaction())

    def test_partial_compaction_and_remaining_shared_file(self):
        extra = self.store.write_arrays(self.block(10))
        self.manifest["fits"]["success"]["traces"].append(extra)
        self.store.commit(self.manifest)
        self.register()
        self.assertEqual(len(self.release(ids=["success"])["removed"]), 1)
        ledger = fit_ledger(self.output)
        self.assertEqual(ledger["attempts"]["success"]["trace_disposition"], "partial")
        self.assertNotIn("trace_disposition", ledger["attempts"]["failed"])
        with self.assertRaises(CompactedTraceError):
            list(posterior_blocks(self.store, self.manifest["fits"]["success"]))
        self.assertEqual(len(self.release(ids=["failed"])["removed"]), 1)

    def test_missing_or_changed_consumer_outputs_fail_before_removal(self):
        self.register()
        before = self.root.manifest()
        for contents in (None, b"different bytes"):
            with self.subTest(contents=contents):
                path = Path(self.summary["path"])
                if contents is None:
                    path.unlink()
                else:
                    path.write_bytes(contents)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.release()
                self.assertEqual(self.root.manifest(), before)
                self.assertIsNone(self.store.compaction())
                self.assertTrue(self.raw_path().exists())

    def test_current_checkpoint_and_schema_rechecked_on_retry(self):
        self.register()
        with patch("rkm_compaction.atomic_json", side_effect=OSError("commit failed")):
            with self.assertRaisesRegex(OSError, "commit failed"):
                self.release()
        self.valid = False  # Immutable bytes still match, but current state rolled back.
        with self.assertRaisesRegex(ValueError, "no longer verifies"):
            self.collect()
        self.assertTrue(self.raw_path().exists())
        self.valid = True
        self.assertEqual(len(self.collect()["removed"]), 1)

    def test_legacy_consumer_schema_is_not_durable_release(self):
        self.checkpoint = self.artifact("legacy.json", b'{"schema":1}')
        self.register()
        with self.assertRaisesRegex(ValueError, "no longer verifies"):
            self.release()
        self.assertTrue(self.raw_path().exists())

    def test_interrupted_unlink_is_committed_and_retryable(self):
        self.register()
        unlink = Path.unlink
        def stop(path, *args, **kw):
            if path == self.raw_path():
                raise OSError("unlink interrupted")
            return unlink(path, *args, **kw)
        with patch.object(Path, "unlink", stop):
            with self.assertRaisesRegex(OSError, "unlink interrupted"):
                self.release()
        self.assertTrue(self.raw_path().exists())
        with self.assertRaises(CompactedTraceError):
            self.store.read_arrays(self.refs["success"])
        self.assertEqual(fit_ledger(self.output)["attempts"]["success"]["trace_disposition"], "compacted")
        self.valid = False
        with self.assertRaisesRegex(ValueError, "no longer verifies"):
            self.collect()
        self.valid = True
        self.assertEqual(len(self.collect()["removed"]), 1)

    def test_interruption_after_unlink_does_not_repeat_removal(self):
        self.register()
        def fail_after_unlink(path):
            if Path(path) == self.store.directory and not self.raw_path().exists():
                raise OSError("directory sync interrupted")
        with patch("rkm_compaction._sync_directory", side_effect=fail_after_unlink):
            with self.assertRaisesRegex(OSError, "directory sync interrupted"):
                self.release()
        self.assertFalse(self.raw_path().exists())
        self.assertEqual(self.collect()["removed"], [])

    def test_retry_syncs_visible_compaction_record_before_unlink(self):
        self.register()
        from rkm_storage import _sync_directory
        def fail_record_directory_sync(path):
            if Path(path) == self.store.directory:
                raise OSError("record directory sync failed")
            _sync_directory(path)
        # atomic_json publishes via rename, but its final directory fsync fails.
        with patch("rkm_storage._sync_directory", side_effect=fail_record_directory_sync):
            with self.assertRaisesRegex(OSError, "record directory sync failed"):
                self.release()
        record_path = self.store.directory / "compaction.json"
        visible_record = record_path.read_bytes()
        self.assertTrue(self.raw_path().exists())
        # The unchanged visible record must not bypass durability on retry.
        with patch("rkm_compaction._sync_directory", side_effect=fail_record_directory_sync):
            with self.assertRaisesRegex(OSError, "record directory sync failed"):
                self.collect()
        self.assertEqual(record_path.read_bytes(), visible_record)
        self.assertTrue(self.raw_path().exists())
        events = []
        import os
        fsync, unlink = os.fsync, Path.unlink
        def record_fsync(fd):
            if os.fstat(fd).st_ino == record_path.stat().st_ino:
                events.append("record fsync")
            return fsync(fd)
        def directory_fsync(path):
            _sync_directory(path)
            if Path(path) == self.store.directory:
                events.append("directory fsync")
        def checked_unlink(path, *args, **kw):
            if path == self.raw_path():
                self.assertEqual(events, ["record fsync", "directory fsync"])
                events.append("unlink")
            return unlink(path, *args, **kw)
        with patch("rkm_compaction.os.fsync", side_effect=record_fsync), \
             patch("rkm_compaction._sync_directory", side_effect=directory_fsync), \
             patch.object(Path, "unlink", checked_unlink):
            self.assertEqual(len(self.collect()["removed"]), 1)
        self.assertEqual(events, ["record fsync", "directory fsync", "unlink", "directory fsync"])

    def test_artifacts_reverified_after_removal_commit(self):
        self.register()
        unlink = Path.unlink
        def stop(path, *args, **kw):
            if path == self.raw_path():
                raise OSError("stop")
            return unlink(path, *args, **kw)
        with patch.object(Path, "unlink", stop), self.assertRaises(OSError):
            self.release()
        Path(self.summary["path"]).write_text("changed after release")
        with self.assertRaisesRegex(ValueError, "hash-mismatched"):
            self.collect()
        self.assertTrue(self.raw_path().exists())

    def test_current_state_rechecked_after_raw_file_inspection(self):
        self.register()
        count = 0
        def validator(*args):
            nonlocal count
            count += 1
            return count <= len(self.ids)  # First validation succeeds, second refuses.
        with self.assertRaisesRegex(ValueError, "no longer verifies"):
            self.release(validate=validator)
        self.assertTrue(self.raw_path().exists())
        self.assertIsNone(self.store.compaction())

    def test_raw_read_audit_and_resume_refuse_without_model_work(self):
        self.register()
        self.release()
        operations = [lambda: admitted_draws(self.output, "success"),
                      lambda: admitted_draws(self.output, "failed"),
                      lambda: retained_trace(self.store, "success", self.fits["success"]),
                      lambda: list(posterior_blocks(self.store, self.fits["success"])),
                      lambda: diagnose_retained(self.store, "success", self.fits["success"], ["x"], 1.02),
                      lambda: self.store.restore(self.manifest["checkpoint"], None)]
        for operation in operations:
            with self.subTest(operation=operation), self.assertRaisesRegex(CompactedTraceError, "recompute"):
                operation()
        for runner in (run_fits, sample_fits):
            with self.assertRaises(CompactedTraceError):
                runner(None, [SimpleNamespace(fit_id="success")], self.output,
                       batch_size=1, segment_draws=1, resume=True)
        with patch("rkm_fits.diagnose_retained", side_effect=AssertionError("rediagnosed")):
            self.assertEqual(finalize_fit_diagnostics(self.output), fit_ledger(self.output))

    def test_preserve_carry_and_unreferenced_orphans(self):
        # A content-addressed raw block that is also a carry input is protected.
        self.manifest["carry_for_later"] = self.refs["success"]
        self.store.commit(self.manifest)
        orphan = self.store.write_arrays(dict(orphan=[3]))
        self.register()
        self.assertFalse(self.release()["removed"])
        self.assertTrue(self.raw_path().exists())
        self.assertTrue((self.store.directory / orphan["file"]).exists())

    def test_standalone_blocks_and_failed_fit_are_compactable(self):
        refs = {i: self.store.write_arrays(self.block(n)) for n, i in enumerate(self.ids)}
        for i in self.ids:
            self.manifest["fits"][i]["traces"] = [refs[i]]
        self.store.commit(self.manifest)
        self.register()
        self.assertEqual(len(self.release()["removed"]), 2)
        self.assertEqual(fit_ledger(self.output)["attempts"]["failed"]["status"], "quorum_failed")

    def test_unknown_packed_slice_refuses_file_deletion(self):
        self.manifest["fits"]["failed"]["traces"] = []
        self.store.commit(self.manifest)
        self.register()
        with self.assertRaisesRegex(ValueError, "unaccounted"):
            self.release()
        self.assertTrue(self.raw_path().exists())

    def test_corrupted_raw_trace_is_not_a_successful_audit(self):
        self.register()
        with self.raw_path().open("r+b") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.release()
        self.assertTrue(self.raw_path().exists())
        self.assertIsNone(self.store.compaction())

    def test_consumer_artifact_cannot_be_deleted_or_mutated_by_release(self):
        self.register()
        for path in (self.raw_path(), self.output / "manifest.json"):
            artifact = dict(path=str(path), sha256=file_digest(path))
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "separate artifact"):
                self.release(outputs=[artifact])
        self.assertTrue(self.raw_path().exists())

    def test_writer_guard_and_validator_order(self):
        self.register()
        def validator(*args):
            with self.assertRaisesRegex(RuntimeError, "another writer"):
                with output_lock(self.output):
                    pass
            self.assertTrue(self.raw_path().exists())
            self.assertIsNone(self.store.compaction())
            return self.validate(*args)
        self.release(validate=validator)
        with output_lock(self.output):
            with self.assertRaisesRegex(RuntimeError, "another writer"):
                self.collect()

    def test_release_is_immutable_and_requires_validator(self):
        self.register()
        self.release()
        with self.assertRaises(TypeError):
            compact_fit_traces(self.output)
        alternative = self.artifact("different.json", b"{}")
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.release(outputs=[alternative])

    def test_precheckpoint_recovery_remains_raw(self):
        # No consumer release was committed. A stale root is recovered from
        # the batch commit and all bytes remain readable.
        self.register()
        ledger = self.root.manifest()
        ledger["attempts"] = {i: dict(status="pending", group=self.group) for i in self.ids}
        self.root.commit(ledger)
        self.assertFalse(self.collect()["removed"])
        self.assertEqual(fit_ledger(self.output)["attempts"]["success"]["status"], "complete")
        np.testing.assert_equal(admitted_draws(self.output, "success")["draws"], [[0.], [1.]])
        template = dict(position=np.arange(3, dtype=np.float32), count=np.array(2, dtype=np.int32))
        checkpoint = self.store.checkpoint(template)
        restored = self.store.restore(checkpoint, template)
        for key in template:
            np.testing.assert_array_equal(restored[key], template[key])

    def test_registration_requires_existing_run(self):
        absent = self.directory / "absent"
        with self.assertRaises(FileNotFoundError):
            register_fit_consumer(absent, "study", self.ids)
        self.assertFalse((absent / "manifest.json").exists())

    def test_manifest_or_registry_rollback_cannot_grant_retry(self):
        self.register()
        before = self.root.manifest()
        unlink = Path.unlink
        def stop(path, *args, **kw):
            if path == self.raw_path():
                raise OSError("stop")
            return unlink(path, *args, **kw)
        with patch.object(Path, "unlink", stop), self.assertRaises(OSError):
            self.release()
        self.root.commit(before)
        with self.assertRaisesRegex(ValueError, "registry"):
            self.collect()
        self.assertTrue(self.raw_path().exists())


if __name__ == "__main__":
    unittest.main()
