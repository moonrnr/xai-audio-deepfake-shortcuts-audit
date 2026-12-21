from pathlib import Path


def check_patches(repo: str | Path, patch_checks: dict[str, dict[str, list[str]]]) -> None:
    """Check the content of patched files without git: every "present" text must be in the
    file and no "absent" text may be in it (plain text, not a pattern).

    :param repo: Folder of the repository.
    :param patch_checks: Path relative to repo -> {"present": [...], "absent": [...]}
        (config.MODELS[model]["patch_checks"]).
    :raises ValueError: On the first file that is missing or whose content does not match,
        naming the file and the text.
    """
    for relative, texts in patch_checks.items():
        path = Path(repo) / relative
        if not path.is_file():
            raise ValueError(f"patched file not found: {path}")
        content = path.read_text(encoding="utf-8")
        for text in texts["present"]:
            if text not in content:
                raise ValueError(f"{path}: the patch is missing, text not found: {text!r}")
        for text in texts["absent"]:
            if text in content:
                raise ValueError(f"{path}: unpatched text still present: {text!r}")
