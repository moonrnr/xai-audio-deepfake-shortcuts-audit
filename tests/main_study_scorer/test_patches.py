import re
import shutil
import subprocess
from pathlib import Path

import pytest

from main_study_scorer.config import FAIRSEQ_DIR, MODELS, PATCH_SUFFIX
from main_study_scorer.provenance.check_patched_repo import check_patched_repo
from main_study_scorer.provenance.check_patches import check_patches
from main_study_scorer.provenance.git_modified_files import git_modified_files

# unpatched local clone of TakHemlata/SSL_Anti-spoofing (not in git; tests skipped without it)
SSL_CLONE = Path(__file__).resolve().parents[2] / "external" / "SSL_Anti-spoofing"
PATCH_CHECKS = MODELS["wav2vec_la"]["patch_checks"]


def apply_setup_patches(root: Path) -> None:
    """The two patches of setup_runpod.sh (steps 2 and 2b), copied in their effect: the
    weights_only text replacement in checkpoint_utils.py and the np.float / np.int regex in
    the three other files."""
    path = root / FAIRSEQ_DIR / "checkpoint_utils.py"
    old = 'torch.load(f, map_location=torch.device("cpu"))'
    new = 'torch.load(f, map_location=torch.device("cpu"), weights_only=False)'
    path.write_text(path.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
    pattern = re.compile(r"\bnp\.(float|int)\b(?![0-9_])")
    for relative in [
        "data/indexed_dataset.py",
        "data/data_utils.py",
        "modules/dynamic_crf_layer.py",
    ]:
        path = root / FAIRSEQ_DIR / relative
        text = pattern.sub(lambda match: match.group(1), path.read_text(encoding="utf-8"))
        path.write_text(text, encoding="utf-8")


def copy_patched_files(target: Path) -> None:
    for relative in PATCH_CHECKS:
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SSL_CLONE / relative, target / relative)


def test_both_wav2vec_models_check_the_same_files():
    assert MODELS["wav2vec_la"]["patch_checks"] == MODELS["wav2vec_df"]["patch_checks"]
    assert sorted(PATCH_CHECKS) == sorted(MODELS["wav2vec_la"]["patched_files"])
    assert len(PATCH_CHECKS) == 4


@pytest.mark.skipif(not SSL_CLONE.is_dir(), reason="external/SSL_Anti-spoofing not found")
def test_patch_texts_on_the_unpatched_clone():
    """Every "absent" text is in the unpatched file (so the check can see a missing patch) and
    no "present" text is in it (so it proves the patch)."""
    for relative, texts in PATCH_CHECKS.items():
        content = (SSL_CLONE / relative).read_text(encoding="utf-8")
        for text in texts["absent"]:
            assert text in content, (relative, text)
        for text in texts["present"]:
            assert text not in content, (relative, text)


@pytest.mark.skipif(not SSL_CLONE.is_dir(), reason="external/SSL_Anti-spoofing not found")
def test_check_patches_unpatched_clone_stops():
    with pytest.raises(ValueError, match="checkpoint_utils.py: the patch is missing"):
        check_patches(SSL_CLONE, PATCH_CHECKS)


@pytest.mark.skipif(not SSL_CLONE.is_dir(), reason="external/SSL_Anti-spoofing not found")
def test_check_patches_after_the_setup_patches(tmp_path):
    copy_patched_files(tmp_path)
    apply_setup_patches(tmp_path)

    check_patches(tmp_path, PATCH_CHECKS)  # no error


def test_check_patches_names_the_file_and_the_text(tmp_path):
    (tmp_path / "a.py").write_text("x = float(1)\n")
    checks = {"a.py": {"present": ["float("], "absent": ["np.float("]}}
    check_patches(tmp_path, checks)  # no error

    (tmp_path / "a.py").write_text("x = np.float(1)\n")
    with pytest.raises(ValueError, match=r"a\.py: unpatched text still present: 'np\.float\('"):
        check_patches(tmp_path, checks)

    (tmp_path / "a.py").write_text("x = 1\n")
    with pytest.raises(ValueError, match=r"a\.py: the patch is missing, text not found"):
        check_patches(tmp_path, checks)


def test_check_patches_missing_file(tmp_path):
    with pytest.raises(ValueError, match="patched file not found"):
        check_patches(tmp_path, {"b.py": {"present": [], "absent": []}})


def git(folder, *args):
    return subprocess.run(
        ["git", "-C", str(folder), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def make_repo(folder: Path) -> str:
    """A git repository with three committed files; returns the commit."""
    git(folder, "init", "-q")
    for name in ["p1.py", "p2.py", "other.py"]:
        (folder / name).write_text("x = np.float(1)\n")
    git(folder, "add", ".")
    git(folder, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "first")
    return git(folder, "rev-parse", "HEAD")


def patched_config(commit: str) -> dict:
    checks = {"present": ["x = float(1)"], "absent": ["np.float("]}
    return {
        "repo_commit": commit,
        "patched_files": ["p1.py", "p2.py"],
        "patch_checks": {"p1.py": checks, "p2.py": checks},
    }


def test_git_modified_files(tmp_path):
    """Modified tracked files with their status; untracked files (e.g. __pycache__ or the
    xlsr2_300m.pt symlink) do not count; no repository -> None."""
    make_repo(tmp_path)
    assert git_modified_files(tmp_path) == []

    (tmp_path / "p1.py").write_text("x = float(1)\n")
    (tmp_path / "xlsr2_300m.pt").write_bytes(b"x")
    (tmp_path / "other.py").unlink()
    assert sorted(git_modified_files(tmp_path)) == [(" D", "other.py"), (" M", "p1.py")]

    assert git_modified_files(tmp_path.parent / "does_not_exist") is None


def test_check_patched_repo_ok(tmp_path):
    commit = make_repo(tmp_path)
    for name in ["p1.py", "p2.py"]:
        (tmp_path / name).write_text("x = float(1)\n")
    (tmp_path / "untracked.pt").write_bytes(b"x")

    assert check_patched_repo(tmp_path, patched_config(commit)) == f"{commit}{PATCH_SUFFIX}"


def test_check_patched_repo_other_modified_file_stops(tmp_path):
    commit = make_repo(tmp_path)
    for name in ["p1.py", "p2.py", "other.py"]:
        (tmp_path / name).write_text("x = float(1)\n")

    with pytest.raises(ValueError, match="the modified files must be exactly"):
        check_patched_repo(tmp_path, patched_config(commit))


def test_check_patched_repo_file_of_the_list_not_modified_stops(tmp_path):
    commit = make_repo(tmp_path)
    (tmp_path / "p1.py").write_text("x = float(1)\n")

    with pytest.raises(ValueError, match="the modified files must be exactly"):
        check_patched_repo(tmp_path, patched_config(commit))


def test_check_patched_repo_deleted_file_of_the_list_stops(tmp_path):
    commit = make_repo(tmp_path)
    (tmp_path / "p1.py").write_text("x = float(1)\n")
    (tmp_path / "p2.py").unlink()

    with pytest.raises(ValueError, match="the modified files must be exactly"):
        check_patched_repo(tmp_path, patched_config(commit))


def test_check_patched_repo_wrong_content_stops(tmp_path):
    commit = make_repo(tmp_path)
    (tmp_path / "p1.py").write_text("x = float(1)\n")
    (tmp_path / "p2.py").write_text("x = np.float(1)  # changed, but not patched\n")

    with pytest.raises(ValueError, match=r"p2\.py: the patch is missing"):
        check_patched_repo(tmp_path, patched_config(commit))


def test_check_patched_repo_wrong_commit_stops(tmp_path):
    make_repo(tmp_path)

    with pytest.raises(ValueError, match="the plan expects 0000"):
        check_patched_repo(tmp_path, patched_config("0000"))


def test_check_patched_repo_without_git_stops(tmp_path):
    with pytest.raises(ValueError, match="has no git"):
        check_patched_repo(tmp_path, patched_config("0000"))
