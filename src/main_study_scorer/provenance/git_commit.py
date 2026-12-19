import subprocess
from pathlib import Path

from main_study_scorer.config import UNKNOWN_COMMIT


def git_commit(folder: str | Path) -> str:
    """Git commit of a repository folder (e.g. the authors' model repository).

    "-dirty" is added when a tracked file has local changes. Untracked files do not count:
    Python writes __pycache__ into the folder when the model code is imported.

    :param folder: Folder inside the repository.
    :returns: The commit hash, the hash + "-dirty", or UNKNOWN_COMMIT if the folder is not a git
        repository or git is not installed.
    """
    try:
        commit = subprocess.run(
            ["git", "-C", str(folder), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN_COMMIT
    return f"{commit}-dirty" if changes else commit
