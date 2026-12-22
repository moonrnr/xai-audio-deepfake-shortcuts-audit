import subprocess
from pathlib import Path


def git_modified_files(folder: str | Path) -> list[tuple[str, str]] | None:
    """Tracked files with local changes in a git repository.

    Untracked files do not count (`--untracked-files=no`): Python writes __pycache__, and on the
    pod the editable install of fairseq writes build files and setup_runpod.sh adds the symlink
    xlsr2_300m.pt, all untracked.

    :param folder: Folder inside the repository.
    :returns: (status, path) for each line of `git status --porcelain --untracked-files=no`,
        e.g. (" M", "fairseq-.../fairseq/checkpoint_utils.py"); the path is relative to the
        repository root; [] if nothing changed; None if the folder is not a git repository or
        git is not installed.
    """
    try:
        output = subprocess.run(
            ["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    # porcelain v1: two status letters, a space, the path
    return [(line[:2], line[3:]) for line in output.splitlines() if line]
