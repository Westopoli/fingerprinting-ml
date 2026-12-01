"""Standing rule: every wf/<name>.py has a wf/<name>.md, and both name the same functions.

In a .md file, a function is named by writing it in backticks with parentheses: `load_traces()`.
"""

import ast
import re
from pathlib import Path

WF_DIR = Path(__file__).resolve().parent.parent / "wf"


def functions_in_code(py_file):
    tree = ast.parse(py_file.read_text())
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}


def functions_in_doc(md_file):
    return set(re.findall(r"`(\w+)\(\)`", md_file.read_text()))


def test_every_code_file_has_a_doc_and_vice_versa():
    code = {p.stem for p in WF_DIR.glob("*.py")}
    docs = {p.stem for p in WF_DIR.glob("*.md")}
    assert code - docs == set(), f"code files with no .md: {sorted(code - docs)}"
    assert docs - code == set(), f".md files with no code: {sorted(docs - code)}"


def test_doc_names_the_same_functions_as_code():
    for py_file in sorted(WF_DIR.glob("*.py")):
        md_file = py_file.with_suffix(".md")
        if not md_file.exists():
            continue  # reported by the test above
        in_code = functions_in_code(py_file)
        in_doc = functions_in_doc(md_file)
        assert in_code - in_doc == set(), f"{md_file.name} does not mention: {sorted(in_code - in_doc)}"
        assert in_doc - in_code == set(), f"{md_file.name} mentions missing functions: {sorted(in_doc - in_code)}"
