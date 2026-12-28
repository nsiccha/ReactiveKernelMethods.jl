"""Fresh-source checks: run with the JAX Python and Treebars' Python directory."""
import sys
sys.dont_write_bytecode = True

import ast
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
TREEBARS = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else None


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def environment(path):
    env = dict(os.environ, PYTHONPATH=str(path))
    for key in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX"):
        env.pop(key, None)
    return env


def outside_imports(script):
    """The modules outside the standard library that a script imports as it starts."""
    names, waiting = set(), list(ast.parse(script.read_text()).body)
    while waiting:
        node = waiting.pop()
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module.split(".")[0])
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            waiting.extend(ast.iter_child_nodes(node))
    return names - sys.stdlib_module_names


class SourceImports(unittest.TestCase):
    def test_bundled_helpers(self):
        self.assertIsNotNone(TREEBARS, "pass Treebars' python directory")
        code = "import rkm_jax, treebars, rkm_bundle, rkm_fits, rkm_svi; import rkm_compaction; print('imports passed')"
        for mode in ("control", "flag", "environment"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                for source in (ROOT / "python").glob("*.py"):
                    shutil.copy2(source, root)
                shutil.copy2(TREEBARS / "treebars.py", root)
                before = snapshot(root)
                env = environment(root)
                flags = ["-B"] if mode == "flag" else []
                if mode == "environment":
                    env["PYTHONDONTWRITEBYTECODE"] = "1"
                result = subprocess.run([sys.executable, *flags, "-c", code], env=env,
                                        text=True, capture_output=True, check=True)
                self.assertEqual(result.stdout.strip(), "imports passed")
                if mode == "control":
                    self.assertTrue(list(root.rglob("*.pyc")))
                    self.assertNotEqual(snapshot(root), before)
                else:
                    self.assertEqual(snapshot(root), before)

    def test_standalone_drivers(self):
        # Stop at the first import from outside the standard library, using real
        # source modules that raise a sentinel. This checks import-time writes
        # without running fits. A script that imports nothing from outside
        # writes no bytecode, so it is not started. The helpers are modules
        # that a script imports, and no scripts.
        helpers = {"python_imports.py", "rkm_blackjax.py", "reactive_nuts_candidate.py",
                   "blackjax_gradient_work.py", "emitted.py", "summary.py", "inference_summary.py",
                   "changed_runner.py", "same_shape.py"}
        drivers = [p for area in ("test", "examples", "benchmark")
                   for p in (ROOT / area).rglob("*.py")
                   if "generated" not in p.parts and p.name not in helpers]
        started = 0
        for driver in drivers:
            outside = outside_imports(driver)
            if not outside:
                continue
            started += 1
            with self.subTest(driver=str(driver.relative_to(ROOT))), TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / driver.name
                shutil.copy2(driver, source)
                for name in outside | {"jax", "numpy", "blackjax", "treebars", "emitted"}:
                    (root / f"{name}.py").write_text("raise RuntimeError('RKM_IMPORT_SENTINEL')\n")
                before = snapshot(root)
                result = subprocess.run([sys.executable, str(source)], env=environment(root),
                                        text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("RKM_IMPORT_SENTINEL", result.stderr)
                self.assertEqual(snapshot(root), before)
        self.assertGreater(started, 0)
        print(f"{started} of {len(drivers)} scripts import from outside the standard library")


if __name__ == "__main__":
    unittest.main()
