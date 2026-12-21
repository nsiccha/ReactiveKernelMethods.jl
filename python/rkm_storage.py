"""Checksummed, non-executable storage for fit traces and complete JAX carries.

A manifest is the sole commit point. Content-addressed blocks written before
it are harmless orphans after a crash. Reading requires a freshly initialized
carry with exactly the recorded leaf schema; no code or pickle is loaded from
the checkpoint. Explicit post-consumer removal has its own compaction manifest,
committed before unlink. One writer owns an output directory at a time.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile

import jax
import numpy as np

FORMAT = 1


class CompactedTraceError(RuntimeError):
    """Raw traces were explicitly released; reading/resuming requires recomputation."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    data = canonical(value)
    fd, temporary = tempfile.mkstemp(prefix=".manifest-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def output_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another writer owns {directory}") from error
        yield


def _schema(tree):
    pairs, structure = jax.tree_util.tree_flatten_with_path(tree)
    entries, arrays = [], {}
    for i, (path, leaf) in enumerate(pairs):
        name = f"leaf_{i}"
        key = jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key) if hasattr(leaf, "dtype") else False
        impl = str(jax.random.key_impl(leaf)) if key else None
        array = np.asarray(jax.random.key_data(leaf) if key else leaf)
        if array.dtype.hasobject or array.dtype.kind not in "biufc":
            raise TypeError(f"checkpoint leaf {path} has unsupported dtype {array.dtype}")
        entries.append(dict(name=name, path=jax.tree_util.keystr(path), shape=list(array.shape),
                            dtype=array.dtype.str, prng=impl))
        arrays[name] = array
    return dict(tree=str(structure), leaves=entries), arrays, structure


def carry_arrays(carry):
    """The schema and named host arrays of a carry, for `carry_from_arrays`."""
    schema, arrays, _ = _schema(carry)
    return schema, arrays


def carry_from_arrays(schema, arrays, template):
    """Rebuild a carry of `template`'s structure on the device from its named arrays."""
    expected, _, structure = _schema(template)
    if schema != expected:
        raise ValueError("checkpoint carry schema differs from the initialized executable")
    leaves = []
    for entry in schema["leaves"]:
        array = arrays[entry["name"]]
        if list(array.shape) != entry["shape"] or array.dtype.str != entry["dtype"]:
            raise ValueError("checkpoint leaf shape or dtype differs from schema")
        leaf = jax.device_put(array)
        if entry["prng"] is not None:
            leaf = jax.random.wrap_key_data(leaf, impl=entry["prng"])
        leaves.append(leaf)
    return jax.tree.unflatten(structure, leaves)


def _save_arrays(stream, arrays):
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    for key, array in arrays.items():
        if not key.isidentifier() or array.dtype.hasobject:
            raise ValueError("blocks require identifier names and non-object arrays")
    np.savez(stream, **arrays)


def _load_arrays(source):
    with np.load(source, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _temporary_block(self):
        fd, temporary = tempfile.mkstemp(prefix=".block-", dir=self.directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                yield stream, Path(temporary)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def _publish(self, stream, temporary, name):
        stream.flush()
        os.fsync(stream.fileno())
        os.replace(temporary, self.directory / name)
        _sync_directory(self.directory)

    def write_arrays(self, arrays):
        with self._temporary_block() as (stream, temporary):
            _save_arrays(stream, arrays)
            stream.flush()
            checksum = file_digest(temporary)
            name = f"{checksum}.npz"
            self._publish(stream, temporary, name)
            return dict(file=name, sha256=checksum, bytes=stream.tell())

    def write_round(self, blocks):
        """Publish one round of (fit id, arrays) pairs and index its NPZ slices."""
        references = {}
        # The ordered, fixed-size slice digests identify the entire file.
        round_hash = hashlib.sha256()
        with self._temporary_block() as (stream, temporary):
            for fit_id, arrays in blocks:
                with io.BytesIO() as archive:
                    _save_arrays(archive, arrays)
                    with archive.getbuffer() as data:
                        checksum = hashlib.sha256(data).digest()
                        references[fit_id] = dict(offset=stream.tell(), bytes=len(data), sha256=checksum.hex())
                        round_hash.update(checksum)
                        stream.write(data)
            if references:
                name = f"{round_hash.hexdigest()}.npzpack"
                self._publish(stream, temporary, name)
                for reference in references.values():
                    reference["file"] = name
        return references

    def read_arrays(self, reference):
        with self.checked_source(reference) as source:
            return _load_arrays(source)

    def compaction(self):
        path = self.directory / "compaction.json"
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        if record.get("format") != FORMAT:
            raise ValueError("unsupported compaction version")
        return record

    def require_raw(self, references=None):
        record = self.compaction()
        if record and (references is None or any(r["file"] in record["files"] for r in references)):
            raise CompactedTraceError(
                f"raw traces in {self.directory} are compacted; recompute into a new output "
                "to read raw draws or resume exactly (historical hashes are not a raw audit)")

    @contextmanager
    def checked_source(self, reference):
        """Verify a stored block without decoding its arrays (also used before compaction)."""
        self.require_raw([reference])
        name = reference["file"]
        if "offset" in reference:
            offset, size = reference["offset"], reference["bytes"]
            if (not re.fullmatch(r"[0-9a-f]{64}\.npzpack", name)
                    or type(offset) is not int or type(size) is not int or offset < 0 or size <= 0):
                raise ValueError("invalid round block reference")
            with (self.directory / name).open("rb") as stream:
                if offset + size > os.fstat(stream.fileno()).st_size:
                    raise ValueError(f"truncated round block: {name} at {offset}")
                stream.seek(offset)
                data = stream.read(size)
            if len(data) != size or digest(data) != reference["sha256"]:
                raise ValueError(f"checksum mismatch: {name} at {offset}")
            with io.BytesIO(data) as source:
                yield source
            return
        if name != f"{reference['sha256']}.npz" or Path(name).name != name:
            raise ValueError("invalid block reference")
        path = self.directory / name
        if path.stat().st_size != reference["bytes"] or file_digest(path) != reference["sha256"]:
            raise ValueError(f"checksum mismatch: {name}")
        yield path

    def checkpoint(self, carry):
        schema, arrays, _ = _schema(carry)
        return dict(block=self.write_arrays(arrays), schema=schema)

    def discard(self, reference):
        """Remove a standalone block that the committed manifest no longer references.

        Call it only after that commit: a stop before the removal leaves an orphan.
        """
        name = reference["file"]
        if "offset" in reference or name != f"{reference['sha256']}.npz" or Path(name).name != name:
            raise ValueError("only a standalone block can be discarded")
        (self.directory / name).unlink(missing_ok=True)

    def restore(self, checkpoint, template):
        self.require_raw()
        arrays = self.read_arrays(checkpoint["block"])
        if set(arrays) != {entry["name"] for entry in checkpoint["schema"]["leaves"]}:
            raise ValueError("checkpoint leaf names differ from schema")
        return carry_from_arrays(checkpoint["schema"], arrays, template)

    def commit(self, manifest):
        atomic_json(self.directory / "manifest.json", dict(manifest, format=FORMAT))

    def manifest(self):
        manifest = json.loads((self.directory / "manifest.json").read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError("unsupported manifest version")
        return manifest
