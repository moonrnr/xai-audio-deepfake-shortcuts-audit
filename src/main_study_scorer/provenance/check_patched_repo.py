import subprocess
from pathlib import Path

from main_study_scorer.config import PATCH_SUFFIX
from main_study_scorer.provenance.check_patches import check_patches
from main_study_scorer.provenance.git_modified_files import git_modified_files


def check_patched_repo(repo: str | Path, model_config: dict) -> str:
    """Check a repository that is patched on purpose (SSL_Anti-spoofing: its bundled fairseq).

    1. git: the commit is the one of the plan;
    2. git: the modified tracked files are exactly model_config["patched_files"], each with
       status "M" (no other changed, deleted or renamed file; none of the list missing);
    3. without git: the content of each patched file (check_patches).
    Unlike git_commit for the other models, a folder without git stops the program, because
    steps 1 and 2 cannot be done.

    :param repo: Folder of the authors' repository.
    :param model_config: config.MODELS[model] with repo_commit, patched_files, patch_checks.
    :returns: The value of model_repo_commit in the log: "<commit>+patch".
    :raises ValueError: If a check fails or the folder has no git.
    """
    modified = git_modified_files(repo)
    if modified is None:
        raise ValueError(f"{repo} has no git, the commit and the patched files cannot be checked")
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except subprocess.CalledProcessError as error:  # e.g. a repository without a commit
        raise ValueError(f"{repo}: git rev-parse HEAD failed: {error.stderr.strip()}") from error
    if commit != model_config["repo_commit"]:
        raise ValueError(f"{repo} is at {commit}, the plan expects {model_config['repo_commit']}")
    expected = sorted(model_config["patched_files"])
    # only lines with status M count, so a deleted file of the list (status D) also stops it
    modified_only = sorted(path for status, path in modified if "M" in status)
    if modified_only != expected or len(modified) != len(expected):
        raise ValueError(
            f"{repo}: the modified files must be exactly {expected} (status M); git lists "
            f"{[f'{status.strip()} {path}' for status, path in modified]}"
        )
    check_patches(repo, model_config["patch_checks"])
    return f"{commit}{PATCH_SUFFIX}"
