"""A resume after something that a fit is built through has changed.

For test/fit_edges.py, test/replica_exchange.py and test/warmuphmc_ode_bundle.py.

A fit's restart identity holds a digest of each file that runs it: of
``RUNNER_FILES``, which ``rkm_fits._environment`` reads for every fit, and for
replica exchange also of ``REPLICA_FILES``, which ``ReplicaExchangeBundle``
reads when it is made. Both look beside their own ``__file__``. ``runner_copy``
points both at a copy of that directory, so a test changes a file without
touching the package's. The code that runs is the code that was imported, and
only the digests see the copy.
"""
from contextlib import contextmanager
import importlib.metadata
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import rkm_fits
import rkm_replica

RUNNER_FILES = ("rkm_fits.py", "rkm_bundle.py", "rkm_checks.py", "rkm_jax.py", "rkm_state.py",
                "rkm_nuts_random.py", "rkm_storage.py", "rkm_trace.py", "rkm_warmuphmc.py", "rkm_stream.py",
                "rkm_lanes.py", "rkm_diagnostics.py", "rkm_compaction.py")
REPLICA_FILES = ("rkm_replica.py", "rkm_replica_memory.py", "rkm_nuts_random.py")
# Loaded with the runner and in no digest: `rkm_fits` hands `run_reader` on to a
# caller who reads finished draws, and no fit calls it.
NO_PART_OF_A_FIT = ("rkm_reader.py",)


def loaded_runner_files():
    """The files of the runner's directory that this process has imported."""
    directory = Path(rkm_fits.__file__).parent
    files = [Path(module.__file__) for name, module in list(sys.modules.items())
             if name.startswith("rkm_") and getattr(module, "__file__", None)]
    return {file.name for file in files if file.parent == directory}


@contextmanager
def runner_copy(changed=None):
    """Digest the runner's files from a copy, in which one byte of ``changed`` differs."""
    with TemporaryDirectory() as directory:
        copy = Path(directory)
        for source in Path(rkm_fits.__file__).parent.glob("*.py"):
            shutil.copyfile(source, copy / source.name)
        if changed is not None:
            content = bytearray((copy / changed).read_bytes())
            content[-1] ^= 1
            (copy / changed).write_bytes(content)
        with patch.object(rkm_fits, "__file__", str(copy / "rkm_fits.py")), \
                patch.object(rkm_replica, "__file__", str(copy / "rkm_replica.py")):
            yield


def other_version(package):
    """``package`` is found with another version than the installed one."""
    version = importlib.metadata.version
    return patch("importlib.metadata.version", lambda name: "0+other" if name == package else version(name))


def not_installed(package):
    """``package`` is looked up as one that is not installed."""
    version = importlib.metadata.version

    def lookup(name):
        if name == package:
            raise importlib.metadata.PackageNotFoundError(name)
        return version(name)

    return patch("importlib.metadata.version", lookup)


def check_refused(resume, changed):
    """``resume()`` is refused by the restart identity. ``changed`` names what differs."""
    try:
        resume()
    except ValueError as error:
        assert str(error).startswith("restart identity mismatch"), (changed, error)
    else:
        raise AssertionError(f"a resume went on although {changed} had changed")


def check_changed_files(resume, files):
    """``resume()`` is refused for a change of any one of ``files``. Returns what it gives for an equal copy.

    The equal copy comes first: where it were refused, the refusals after it
    would say nothing about the changed byte. A file that the runner loads
    and no list above names fails first of all, so a new one is not missed.
    """
    unnamed = loaded_runner_files() - {*RUNNER_FILES, *REPLICA_FILES, *NO_PART_OF_A_FIT}
    assert not unnamed, f"the runner loads {sorted(unnamed)}: put each into a digest or say why it is no part of a fit"
    with runner_copy():
        result = resume()
    for name in files:
        with runner_copy(name):
            check_refused(resume, name)
    return result
