import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file (e.g. the weights of a model), read in blocks of 1 MB.

    :param path: Path of the file.
    :returns: The hash as 64 hexadecimal characters.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
