import subprocess
import sys

CODE = """
import sys
from main_study_explainer.cli import main
try:
    main(["--help"])
except SystemExit as exit:
    assert exit.code == 0
assert "torch" not in sys.modules and "captum" not in sys.modules
print("no torch")
"""


def test_help_without_torch():
    result = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--check-stft" in result.stdout and "no torch" in result.stdout
