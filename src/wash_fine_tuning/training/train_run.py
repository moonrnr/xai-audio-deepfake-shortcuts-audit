import time
from pathlib import Path

from main_study_scorer.models.set_determinism import set_determinism
from wash_fine_tuning import __version__
from wash_fine_tuning.config import (
    ADAM_BETAS,
    EPOCH_FILE,
    INPUT_SAMPLES,
    MODEL,
    PROGRESS_STEPS,
    WEIGHT_DECAY,
)
from wash_fine_tuning.model.load_aasist_model import load_aasist_model
from wash_fine_tuning.training.batch_arrays import batch_arrays
from wash_fine_tuning.training.epoch_batches import epoch_batches
from wash_fine_tuning.training.load_epoch import load_epoch
from wash_fine_tuning.training.measure_epoch import measure_epoch
from wash_fine_tuning.training.measurement_data import measurement_data
from wash_fine_tuning.training.penalty_forward import penalty_forward
from wash_fine_tuning.training.penalty_matrices import penalty_matrices
from wash_fine_tuning.training.run_files import (
    append_steps,
    keep_epochs,
    keep_saved_epochs,
    measured_epochs,
    saved_epochs,
)
from wash_fine_tuning.training.set_training_mode import set_training_mode
from wash_fine_tuning.training.step_seed import step_seed
from wash_fine_tuning.training.train_recordings import label_targets
from wash_fine_tuning.training.valid_mean import valid_mean


class TrainingStopped(RuntimeError):
    """The loss or a gradient of a step is not a finite number; the epoch is not saved."""


def train_run(
    args,
    settings: dict,
    recordings,
    paths: dict,
    measure=None,
    stop_after: int | None = None,
):
    """The training of one run, from the weights of the authors or after the last saved epoch.

    loss = cross-entropy (spoof = 0, bona fide = 1) + strength x mean silence share of the
    Grad-CAM maps of the batch (penalty_forward; a map without importance does not count,
    valid_mean). With
    strength 0 no map is computed. Every recording once per epoch (epoch_batches), the Dropout
    of every step from step_seed. After every epoch: first its rows in steps.csv, then the model
    (epoch_<k>.pt: model, optimizer, epoch, version; written under a temporary name). At a
    restart the rows of epochs without a saved model are removed.

    With a measurement list: epoch 0 (the weights of the authors) is measured before the first
    step, every epoch after its model is saved (measure_epoch). At a restart the rows of epochs
    without a complete measurement are removed, and every saved epoch without a measurement is
    measured from its saved model (in a second model, so the training model is not changed).

    :param args: The options (parse_training_arguments).
    :param settings: run_settings (checked against the folder by the caller).
    :param recordings: train_recordings.
    :param paths: run_paths.
    :param measure: train_recordings of the measurement list (subset dev), or None.
    :param stop_after: Stop after this epoch (only for the check); None = all epochs.
    :returns: The model after the last epoch of this start (on the device, training mode).
    :raises TrainingStopped: If a loss or a gradient is not finite (before the weights change).
    """
    # imported only here: torch is needed only where a model runs
    import torch

    set_determinism()
    model = load_aasist_model(args.model_repo, MODEL, args.device)
    prepared = penalty_matrices(model, INPUT_SAMPLES)
    with_penalty = settings["strength"] > 0
    arrays = batch_arrays(recordings, args.audio_dir, prepared["grid"], with_silent=with_penalty)
    targets = label_targets(recordings["label"])
    file_ids = list(recordings["file_id"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["learning_rate"],
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
    )

    done = saved_epochs(paths["models"])
    removed = keep_saved_epochs(paths["steps"], done)
    if done:
        state = load_epoch(paths["models"], done[-1], args.device)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
    print(
        f"{len(recordings)} recordings, {len(arrays['inputs'])} inputs in memory; saved epochs "
        f"{done or 'none'}{f', {removed} rows of an unsaved epoch removed' if removed else ''}; "
        f"epochs {len(done) + 1}-{settings['epochs']} to do",
        flush=True,
    )

    data = None
    if measure is not None:
        data = measurement_data(measure, args.audio_dir, prepared["grid"])
        measured = [epoch for epoch in measured_epochs(paths["dependence"]) if epoch <= len(done)]
        for name in ("with_silence", "without_silence", "measurements", "dependence"):
            keep_epochs(paths[name], measured)
        for epoch in range(len(done) + 1):
            if epoch in measured:
                continue
            if epoch == len(done):  # the model of the training has these weights
                measure_epoch(model, epoch, data, prepared["matrices"], paths, args.device)
                continue
            other = load_aasist_model(args.model_repo, MODEL, args.device)
            if epoch > 0:
                other.load_state_dict(load_epoch(paths["models"], epoch, args.device)["model"])
            measure_epoch(other, epoch, data, prepared["matrices"], paths, args.device)
            del other

    for epoch in range(len(done) + 1, settings["epochs"] + 1):
        set_training_mode(model, settings["batchnorm"])
        batches = epoch_batches(len(recordings), settings["seed"], epoch, settings["batch_size"])
        rows = []
        for step, rows_of_batch in enumerate(batches, start=1):
            torch.manual_seed(step_seed(settings["seed"], epoch, step))
            start = time.perf_counter()
            inputs = torch.as_tensor(arrays["inputs"][rows_of_batch], device=args.device)
            target = torch.as_tensor(targets[rows_of_batch], device=args.device)
            optimizer.zero_grad()
            share, empty_maps = None, 0
            if with_penalty:
                result = penalty_forward(
                    model, inputs, prepared["matrices"], arrays["silent"][rows_of_batch]
                )
                logits = result["logits"]
                share, empty_maps = valid_mean(result["shares"], result["empty"])
            else:
                _, logits = model(inputs)
            cross_entropy = torch.nn.functional.cross_entropy(logits, target)
            loss = cross_entropy + settings["strength"] * share if with_penalty else cross_entropy
            if not torch.isfinite(loss):
                raise TrainingStopped(
                    f"epoch {epoch}, step {step}: the loss is {float(loss.detach())} "
                    f"(cross-entropy {float(cross_entropy.detach())}); epoch {epoch} is not saved"
                )
            loss.backward()
            # a gradient that is not finite would make the weights NaN in this step
            broken = [
                name
                for name, parameter in model.named_parameters()
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            ]
            if broken:
                raise TrainingStopped(
                    f"epoch {epoch}, step {step}: the gradient of {len(broken)} parameters is not "
                    f"finite (e.g. {broken[0]}); epoch {epoch} is not saved"
                )
            optimizer.step()
            if args.device == "cuda":
                torch.cuda.synchronize()
            rows.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "recordings": len(rows_of_batch),
                    "first_file_id": file_ids[rows_of_batch[0]],
                    "cross_entropy": float(cross_entropy.detach()),
                    "silence_share": None if share is None else float(share.detach()),
                    "empty_maps": empty_maps,
                    "seconds": round(time.perf_counter() - start, 4),
                }
            )
            if step % PROGRESS_STEPS == 0 or step == len(batches):
                last = rows[-PROGRESS_STEPS:]
                mean_ce = sum(row["cross_entropy"] for row in last) / len(last)
                shares = [row["silence_share"] for row in last if row["silence_share"] is not None]
                share_text = (
                    f", silence share {100 * sum(shares) / len(shares):.2f} %" if shares else ""
                )
                print(
                    f"epoch {epoch}, step {step} / {len(batches)}: cross-entropy {mean_ce:.4f}"
                    f"{share_text} (mean of the last {len(last)} steps)",
                    flush=True,
                )
        # first the rows, then the model: a restart removes the rows of an unsaved epoch
        append_steps(paths["steps"], rows)
        path = Path(paths["models"]) / EPOCH_FILE.format(epoch=epoch)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "version": __version__,
                "settings": settings,
            },
            temporary,
        )
        temporary.replace(path)
        seconds = sum(row["seconds"] for row in rows)
        empty_total = sum(row["empty_maps"] for row in rows)
        print(
            f"epoch {epoch} saved: {path} ({len(rows)} steps, {seconds:.0f} s, "
            f"{empty_total} maps without importance)",
            flush=True,
        )
        if data is not None:
            measure_epoch(model, epoch, data, prepared["matrices"], paths, args.device)
        if stop_after is not None and epoch >= stop_after:
            print(f"stopped after epoch {epoch} (--stop-after)", flush=True)
            break
    return model
