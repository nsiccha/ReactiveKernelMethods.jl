"""A resume with one byte of a runner file changed, for test/fit_edges.py and test/replica_exchange.py.

A fit's restart identity holds a digest of each file that runs it: of
``RUNNER_FILES``, which ``rkm_fits._environment`` reads for every fit, and for
replica exchange also of ``REPLICA_FILES``, which ``ReplicaExchangeBundle``
reads when it is made. Both look beside their own ``__file__``. ``runner_copy``
points both at a copy of that directory, so a test changes a file without
touching the package's. The code that runs is the code that was imported, and
only the digests see the copy.
"""
from contextlib import contextmanager
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import rkm_fits
import rkm_replica

RUNNER_FILES = ("rkm_fits.py", "rkm_bundle.py", "rkm_jax.py", "rkm_state.py", "rkm_nuts_random.py",
                "rkm_storage.py", "rkm_trace.py", "rkm_warmuphmc.py", "rkm_lanes.py", "rkm_diagnostics.py",
                "rkm_compaction.py")
REPLICA_FILES = ("rkm_replica.py", "rkm_replica_memory.py", "rkm_nuts_random.py")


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


def check_changed_files(resume, files):
    """``resume()`` is refused for a change of any one of ``files``. Returns what it gives for an equal copy.

    The equal copy comes first: where it were refused, the refusals after it
    would say nothing about the changed byte.
    """
    with runner_copy():
        result = resume()
    for name in files:
        with runner_copy(name):
            try:
                resume()
            except ValueError as error:
                assert str(error).startswith("restart identity mismatch"), (name, error)
            else:
                raise AssertionError(f"a resume went on although {name} had changed")
    return result
