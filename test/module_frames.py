"""Where an emitted JAX module raised: the frames of a traceback that lie in the module's text.

For the Python tests that try a form of an emitted module and report what JAX
said. JAX's words name the types and not the statement, and a module has many
statements that convert a value. An emitted module has one function at its top
level, ``bind``, and everything else stands inside it: a kernel whose text the
module keeps as a function of its own stands in ``_build_kernel_<name>``. So a
frame is named with every function that holds its statement, the outermost
first, and the last of them names the kernel.

A function holds the statements of its body. Its ``def`` line, its decorators
and the defaults of its arguments run in what holds the function, and are named
with that.
"""
import ast
import traceback
from pathlib import Path

_HOLDERS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _first_line(statement):
    """The first line of a statement: that of its first decorator, where it has one."""
    return min([statement.lineno, *(decorator.lineno for decorator in getattr(statement, "decorator_list", ()))])


def holders(source):
    """The functions and classes of a module's text, at every depth: the first line of the body, the last line and the name of each.

    An outer one stands before those it holds. A function written on one line
    has that line, with its ``def``.
    """
    found = [(_first_line(node.body[0]), node.end_lineno, node.name) for node in ast.walk(ast.parse(source))
             if isinstance(node, _HOLDERS)]
    return sorted(found, key=lambda held: (held[0], -held[1]))


def holder(held, line):
    """The functions and classes whose body holds ``line``, the outermost first, joined by " > "; of none, the module's top level."""
    return " > ".join(name for first, last, name in held if first <= line <= last) or "the module's top level"


def module_frames(error, file):
    """The frames of ``error``'s traceback in the module of ``file``, the outermost first, one line of words each.

    A line gives the file's name with the number of the line, the functions and
    classes that hold the statement, the outermost first, and the statement. A
    statement that stands in none is at the module's top level, also where it
    stands below a function.
    """
    file = Path(file).resolve()
    # An emitted module is UTF-8 whatever the process's locale is.
    source = file.read_text(encoding="utf-8")
    text = source.splitlines()
    held = holders(source)
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        if frame.lineno is None or not 1 <= frame.lineno <= len(text) or Path(frame.filename).resolve() != file:
            continue
        frames.append(f"{file.name}:{frame.lineno} in {holder(held, frame.lineno)}: {text[frame.lineno - 1].strip()}")
    return frames


def refusal(error, file):
    """What JAX said and where in the module's text it was raised: for a test's report of a refused form."""
    frames = module_frames(error, file) or ["no frame of the traceback lies in the module's text"]
    return "\n".join([f"{type(error).__name__}: {error}"[:800], "In the module's text:", *("  " + frame for frame in frames)])
