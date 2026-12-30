from pathlib import Path

from wash_fine_tuning.config import EPOCH_FILE


def load_epoch(models: str | Path, epoch: int, device: str) -> dict:
    """The saved state of one epoch (epoch_<k>.pt): model, optimizer, epoch, version, settings.

    :param models: Folder of the models of the run.
    :param epoch: The epoch, from 1.
    :param device: Device of the tensors.
    """
    # imported only here: torch is needed only where a model runs
    import torch

    path = Path(models) / EPOCH_FILE.format(epoch=epoch)
    return torch.load(path, map_location=device, weights_only=True)
