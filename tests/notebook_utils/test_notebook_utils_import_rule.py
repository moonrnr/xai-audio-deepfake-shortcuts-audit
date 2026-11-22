import ast
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
PROGRAM_PACKAGES = ["audio_modifier", "xai_audio_deepfake_shortcuts_audit"]


def imported_modules(path):
    """Names of all modules a source file imports, also inside functions."""
    names = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def test_programs_do_not_import_notebook_utils_in_source():
    """No source file of the programs imports notebook_utils (also not lazily)."""
    offenders = [
        str(path.relative_to(SRC))
        for package in PROGRAM_PACKAGES
        for path in (SRC / package).rglob("*.py")
        if any(name.split(".")[0] == "notebook_utils" for name in imported_modules(path))
    ]
    assert offenders == []


def test_importing_programs_does_not_load_notebook_utils():
    """Importing the programs in a fresh interpreter does not load notebook_utils."""
    code = (
        "import sys, audio_modifier, audio_modifier.cli, audio_modifier.modify_file_with_report, "
        "xai_audio_deepfake_shortcuts_audit; "
        "print([m for m in sys.modules if m.split('.')[0] == 'notebook_utils'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
