"""Where an emitted JAX module raised: the frames of a traceback that lie in the module's text.

For the Python tests that try a form of an emitted module and report what JAX
said. JAX's words name the types and not the statement, and a module has many
statements that convert a value. A kernel whose text the module keeps as a
function of its own stands inside ``_build_kernel_<name>``, so the function
that holds a frame's statement names that kernel.
"""
import ast
import traceback
from pathlib import Path


def module_frames(error, file):
    """The frames of ``error``'s traceback in the module of ``file``, the outermost first, one line of words each.

    A line gives the file's name with the number of the line, the function or
    class of the module's top level that holds the statement, and the statement.
    A statement that stands in none of them is at the module's top level, also
    where it stands below one.
    """
    file = Path(file).resolve()
    # An emitted module is UTF-8 whatever the process's locale is.
    source = file.read_text(encoding="utf-8")
    text = source.splitlines()
    holders = [(node.lineno, node.end_lineno, node.name) for node in ast.parse(source).body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        if frame.lineno is None or not 1 <= frame.lineno <= len(text) or Path(frame.filename).resolve() != file:
            continue
        holder = next((name for first, last, name in holders if first <= frame.lineno <= last), "the module's top level")
        frames.append(f"{file.name}:{frame.lineno} in {holder}: {text[frame.lineno - 1].strip()}")
    return frames


def refusal(error, file):
    """What JAX said and where in the module's text it was raised: for a test's report of a refused form."""
    frames = module_frames(error, file) or ["no frame of the traceback lies in the module's text"]
    return "\n".join([f"{type(error).__name__}: {error}"[:800], "In the module's text:", *("  " + frame for frame in frames)])
