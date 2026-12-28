from pathlib import Path

from main_study_explainer.config import VARIANT_NAME


def check_variant_file(model_dir: str | Path, variant: str) -> None:
    """Keeps the maps of different versions of the recordings (--variant) out of one folder.

    The folder of the model gets the file VARIANT_NAME with the variant at the first start with a
    variant other than identity. Later starts must use the same variant. A folder without the
    file that already has something in it (maps, log) holds identity maps (all runs before 0.5.0),
    so it is never changed for identity and refused for another variant.

    :param model_dir: Folder of the model in --output-dir (e.g. .../01_aasist).
    :param variant: --variant of this start.
    :raises ValueError: If the folder belongs to another variant.
    """
    model_dir = Path(model_dir)
    path = model_dir / VARIANT_NAME
    if path.is_file():
        saved = path.read_text(encoding="utf-8").strip()
    elif model_dir.is_dir() and any(model_dir.iterdir()):
        saved = "identity"
    else:
        saved = variant  # a new folder
    if saved != variant:
        raise ValueError(
            f"{model_dir} holds the maps of the variant {saved}, not {variant}; "
            "use another --output-dir"
        )
    if variant != "identity" and not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{variant}\n", encoding="utf-8")
