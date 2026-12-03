"""Explicit consumer release and crash-recoverable raw-trace compaction.

Sampling manifests remain unchanged. A batch's compaction.json is the durable
removal commit point: readers refuse its files even if unlink was interrupted.
Only referenced raw trace files are eligible; carries and other inputs stay.
"""
from collections import defaultdict
from copy import deepcopy
import os
from pathlib import Path
import re

from rkm_storage import (Store, FORMAT, atomic_json, canonical, file_digest,
                         output_lock, _sync_directory)


def _ledger(output):
    from rkm_fits import fit_ledger
    return fit_ledger(output)


def _ids(ledger, fit_ids):
    if isinstance(fit_ids, str) or fit_ids is None:
        raise ValueError("fit_ids must be a nonempty collection of fit IDs")
    ids = sorted(set(fit_ids))
    if not ids or any(i not in ledger["attempts"] for i in ids):
        raise ValueError("fit_ids must name existing fits")
    return ids


def _consumer_name(consumer):
    if not isinstance(consumer, str) or not consumer.strip():
        raise ValueError("consumer must be a nonempty stable identity")


def _group(output, name):
    if not re.fullmatch(r"[0-9a-f]{64}", name):
        raise ValueError("invalid fit group directory")
    path = Path(output) / name
    if path.is_symlink():
        raise ValueError("fit group cannot be a symlink")
    return Store(path)


def register_fit_consumer(output, consumer, fit_ids):
    """Register a raw-data obligation before consumption; repeat calls are harmless.

    Register every downstream consumer before the first release. Unregistered
    fits are never compacted. Registration cannot reopen a compacted fit.
    """
    _consumer_name(consumer)
    with output_lock(output):
        ledger = _ledger(output)
        original = deepcopy(ledger)
        ids = _ids(ledger, fit_ids)
        memberships = ledger.get("trace_consumers", {})
        if (any(cs.get(consumer) is not None for cs in memberships.values()) and
                any(consumer not in memberships.get(i, {}) for i in ids)):
            raise ValueError("cannot extend consumer membership after its first release")
        for fit_id in ids:
            attempt = ledger["attempts"][fit_id]
            consumers = ledger.get("trace_consumers", {}).get(fit_id, {})
            if consumer in consumers:
                continue
            if attempt.get("trace_disposition") in ("partial", "compacted"):
                raise ValueError(f"fit {fit_id!r} is compacted; register a new run instead")
            if any(r is not None for r in consumers.values()):
                raise ValueError("cannot add a consumer after the first release")
            if "group" not in attempt:
                raise ValueError(f"fit {fit_id!r} has no raw trace group")
            ledger.setdefault("trace_consumers", {}).setdefault(fit_id, {}).setdefault(consumer, None)
        if ledger != original:
            Store(output).commit(ledger)
        return ledger


def _artifact(artifact):
    if not isinstance(artifact, dict) or set(artifact) != {"path", "sha256"}:
        raise ValueError("each retained artifact needs path and expected sha256")
    if not isinstance(artifact["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"]):
        raise ValueError("invalid retained artifact SHA256")
    return dict(path=str(Path(artifact["path"]).resolve(strict=True)), sha256=artifact["sha256"])


def _verify_artifacts(receipts, forbidden_paths):
    # Once per physical retained file, even when a checkpoint covers many fits.
    artifacts = {}
    for receipt in receipts:
        for artifact in [receipt["checkpoint"], *receipt["outputs"]]:
            path = Path(artifact["path"])
            if path.resolve() in forbidden_paths:
                raise ValueError("retain a separate artifact, not a raw trace or mutable RKM manifest")
            if path in artifacts and artifacts[path] != artifact["sha256"]:
                raise ValueError("conflicting retained artifact hashes")
            artifacts[path] = artifact["sha256"]
    for path, expected in artifacts.items():
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError(f"missing or hash-mismatched retained consumer artifact: {path}")
        # A caller's scientific verification is an attestation; we verify the
        # exact bytes and flush them and their directory before the removal commit.
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        _sync_directory(path.parent)


def _validate_releases(registry, validate):
    for fit_id, consumers in registry.items():
        for name, release in consumers.items():
            if release is not None and validate(fit_id, name, deepcopy(release)) is not True:
                raise ValueError(f"consumer {name!r} no longer verifies fit {fit_id!r}")


def _references(value):
    if isinstance(value, dict):
        if {"file", "sha256", "bytes"} <= value.keys():
            yield value
        else:
            for child in value.values():
                yield from _references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _references(child)


def _inventory(manifest):
    files = defaultdict(lambda: dict(owners=set(), references={}))
    for fit_id, fit in manifest.get("fits", {}).items():
        for ref in fit["traces"]:
            entry = files[ref["file"]]
            entry["owners"].add(fit_id)
            entry["references"][canonical(ref)] = ref
    # Protect every non-trace storage reference, including carry/adaptation
    # inputs. Content-addressed standalone files may have several roles.
    other = {k: v for k, v in manifest.items() if k != "fits"}
    other["fits"] = {i: {k: v for k, v in f.items() if k != "traces"}
                     for i, f in manifest.get("fits", {}).items()}
    protected = {r["file"] for r in _references(other)}
    return files, protected


def _inspect_file(store, name, entry):
    path = store.directory / name
    if path.is_symlink():
        raise ValueError("raw trace cannot be a symlink")
    refs = list(entry["references"].values())
    for ref in refs:
        with store.checked_source(ref):
            pass
    size = path.stat().st_size
    if "offset" in refs[0]:
        # No unnamed or unaccounted slice of a shared pack can be deleted.
        end = 0
        for ref in sorted(refs, key=lambda r: r["offset"]):
            if ref["offset"] != end:
                raise ValueError(f"unaccounted or overlapping packed trace bytes: {name}")
            end += ref["bytes"]
        if end != size:
            raise ValueError(f"unaccounted packed trace bytes: {name}")
    return dict(bytes=size, sha256=file_digest(path), owners=sorted(entry["owners"]))


def compact_fit_traces(output, *, validate, consumer=None, fit_ids=None, checkpoint=None, outputs=()):
    """Release verified consumer outputs, then remove only fully released raw files.

    With a consumer, supply its registered fit_ids, one durable checkpoint and
    a nonempty sequence of durable outputs, each {path, sha256}. Calling this
    attests that these retain the consumer's scientific results, diagnostics,
    provenance and any inputs needed later, and that it no longer needs raw
    data. Each fit must be finalized (including quorum_failed). Every registered
    consumer must release it before any of its files can be removed.

    The required validate(fit_id, consumer, receipt) callback runs under the
    writer lock on every collection, including retries, and must return True
    after checking the consumer's current checkpoint/schema and completeness.
    Missing/rolled-back consumer state must raise or return False. The callback
    must not mutate the ledger or artifacts or acquire the same lock.

    With only validate, retry collection/recover an interrupted unlink.
    The result lists removed and blocked files, in bytes. No fitting occurs.
    Consumer artifacts must remain immutable and available during recovery.
    """
    output = Path(output)
    if not callable(validate):
        raise TypeError("validate must check the consumer's current durable checkpoint")
    with output_lock(output):
        ledger = _ledger(output)
        registry = ledger.get("trace_consumers", {})
        if consumer is not None:
            _consumer_name(consumer)
            ids = _ids(ledger, fit_ids)
            receipt = dict(checkpoint=_artifact(checkpoint), outputs=[_artifact(a) for a in outputs])
            if not receipt["outputs"]:
                raise ValueError("release requires durable consumer outputs")
            for fit_id in ids:
                if ledger["attempts"][fit_id]["status"] not in ("complete", "quorum_failed"):
                    raise ValueError(f"fit {fit_id!r} is not finalized")
                if consumer not in registry.get(fit_id, {}):
                    raise ValueError(f"consumer {consumer!r} is not registered for {fit_id!r}")
                previous = registry[fit_id][consumer]
                if previous is not None and previous != receipt:
                    raise ValueError("a consumer release is immutable")
                registry[fit_id][consumer] = receipt
        elif fit_ids is not None or checkpoint is not None or outputs:
            raise ValueError("release arguments require a consumer")

        # Read all batch metadata before mutation, including unfinished fits.
        groups = {}
        forbidden_paths = {(output / "manifest.json").resolve()}
        for attempt in ledger["attempts"].values():
            group = attempt.get("group")
            if group is None or group in groups:
                continue
            store = _group(output, group)
            if not (store.directory / "manifest.json").exists():
                continue
            manifest = store.manifest()
            if manifest["identity_hash"] != ledger["identity_hash"]:
                raise ValueError("trace group identity differs from run")
            files, protected = _inventory(manifest)
            forbidden_paths.update((store.directory / name).resolve() for name in files)
            forbidden_paths.add((store.directory / "compaction.json").resolve())
            groups[group] = (store, manifest, files, protected)

        for fit_id, consumers in registry.items():
            if not any(r is not None for r in consumers.values()):
                continue
            group = ledger["attempts"][fit_id].get("group")
            fit = groups[group][1].get("fits", {}).get(fit_id) if group in groups else None
            if not fit or fit.get("outcomes") is None or fit.get("diagnostics") is None:
                raise ValueError(f"fit {fit_id!r} lacks finalized outcomes or diagnostics")

        receipts = [r for consumers in registry.values() for r in consumers.values() if r is not None]
        _verify_artifacts(receipts, forbidden_paths)
        _validate_releases(registry, validate)
        if consumer is not None:
            # Release evidence is durable before any compaction commit or unlink.
            Store(output).commit(ledger)

        result = dict(removed=[], blocked=[], removed_bytes=0)
        for group, (store, manifest, files, protected) in groups.items():
            original = store.compaction()
            record = deepcopy(original) if original else dict(
                format=FORMAT, identity_hash=ledger["identity_hash"],
                manifest_sha256=file_digest(store.directory / "manifest.json"),
                files={}, releases={})
            if (record["identity_hash"] != ledger["identity_hash"] or
                    record["manifest_sha256"] != file_digest(store.directory / "manifest.json")):
                raise ValueError("compaction provenance no longer matches the batch manifest")
            if any(registry.get(i) != cs for i, cs in record["releases"].items()):
                raise ValueError("consumer registry no longer matches committed compaction releases")
            if not record["files"].keys() <= files.keys():
                raise ValueError("compaction contains files outside the trace inventory")
            for name, entry in files.items():
                if name in record["files"]:
                    continue
                eligible = (manifest.get("complete") and name not in protected and
                            all(ledger["attempts"].get(i, {}).get("status") in ("complete", "quorum_failed")
                                and registry.get(i) and all(registry[i].values()) for i in entry["owners"]))
                if not eligible:
                    result["blocked"].append(dict(group=group, file=name, owners=sorted(entry["owners"])))
                    continue
                record["files"][name] = _inspect_file(store, name, entry)
                for fit_id in entry["owners"]:
                    record["releases"][fit_id] = registry[fit_id]
            if not record["files"]:
                continue
            _verify_artifacts([r for cs in record["releases"].values() for r in cs.values()], forbidden_paths)
            _validate_releases(record["releases"], validate)
            if record != original:
                atomic_json(store.directory / "compaction.json", record)
            # A previous atomic_json may have replaced the record, then failed
            # its directory fsync. Visibility is not proof of durability. Flush
            # the record and its directory on every attempt before any unlink,
            # even when this retry has no metadata change to publish.
            with (store.directory / "compaction.json").open("rb") as stream:
                os.fsync(stream.fileno())
            _sync_directory(store.directory)
            # A crash at any subsequent point is recoverable from this record.
            # The hashes are declarations of removed bytes, never a successful
            # audit of absent bytes. Missing files here mean unlink already ran.
            for name, entry in record["files"].items():
                path = store.directory / name
                if not path.exists():
                    continue
                if path.is_symlink() or path.stat().st_size != entry["bytes"] or file_digest(path) != entry["sha256"]:
                    raise ValueError(f"raw file changed after compaction commit: {path}")
                path.unlink()
                result["removed"].append(dict(group=group, file=name, bytes=entry["bytes"], owners=entry["owners"]))
                result["removed_bytes"] += entry["bytes"]
            _sync_directory(store.directory)
        return result
