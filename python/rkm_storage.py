"""Checksummed, non-executable storage for fit traces and complete JAX carries.

A manifest is the sole commit point. Content-addressed blocks written before
it are harmless orphans after a crash. Reading requires a freshly initialized
carry with exactly the recorded leaf schema; no code or pickle is loaded from
the checkpoint. One writer owns an output directory at a time.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import jax
import numpy as np

FORMAT = 1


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


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def write_arrays(self, arrays):
        arrays = {key: np.asarray(value) for key, value in arrays.items()}
        for key, array in arrays.items():
            if not key.isidentifier() or array.dtype.hasobject:
                raise ValueError("blocks require identifier names and non-object arrays")
        fd, temporary = tempfile.mkstemp(prefix=".block-", dir=self.directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            checksum = file_digest(temporary)
            name = f"{checksum}.npz"
            os.replace(temporary, self.directory / name)
            _sync_directory(self.directory)
            return dict(file=name, sha256=checksum, bytes=(self.directory / name).stat().st_size)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def read_arrays(self, reference):
        name = reference["file"]
        if name != f"{reference['sha256']}.npz" or Path(name).name != name:
            raise ValueError("invalid block reference")
        path = self.directory / name
        if path.stat().st_size != reference["bytes"] or file_digest(path) != reference["sha256"]:
            raise ValueError(f"checksum mismatch: {name}")
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def checkpoint(self, carry):
        schema, arrays, _ = _schema(carry)
        return dict(block=self.write_arrays(arrays), schema=schema)

    def restore(self, checkpoint, template):
        schema, _, structure = _schema(template)
        if checkpoint["schema"] != schema:
            raise ValueError("checkpoint carry schema differs from the initialized executable")
        arrays = self.read_arrays(checkpoint["block"])
        if set(arrays) != {entry["name"] for entry in schema["leaves"]}:
            raise ValueError("checkpoint leaf names differ from schema")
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

    def commit(self, manifest):
        atomic_json(self.directory / "manifest.json", dict(manifest, format=FORMAT))

    def manifest(self):
        manifest = json.loads((self.directory / "manifest.json").read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError("unsupported manifest version")
        return manifest
