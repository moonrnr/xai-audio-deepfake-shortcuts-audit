import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from audio_modifier.audio_io.find_ffmpeg import find_ffmpeg
from audio_modifier.config import OUTPUT_FORMATS


def encode_audio(
    waveform: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    output_format: str,
    bitrate_kbps: float | None = None,
) -> Path:
    """Encode a mono float32 waveform with ffmpeg (raw f32le through stdin) and write it.

    ffmpeg writes a temporary file in the output folder, which is renamed to output_path only
    when ffmpeg succeeds, so no output file is left behind after an error. An existing
    output_path is replaced.

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz.
    :param output_path: Path of the output file; missing parent folders are created.
    :param output_format: A key of OUTPUT_FORMATS in config.py.
    :param bitrate_kbps: Constant bitrate in kbps (-b:a) for a lossy format (mp3, aac); must
        be None for a lossless one.
    :returns: Path of the written file.
    :raises ValueError: If the waveform is not a non-empty 1-D float32 array, the format is
        unknown, or a lossy format has no bitrate (or a lossless one has one).
    :raises RuntimeError: If ffmpeg fails or prints an error.
    """
    if waveform.ndim != 1 or waveform.size == 0 or waveform.dtype != np.float32:
        raise ValueError(
            f"expected a non-empty 1-D float32 waveform, got {waveform.dtype} {waveform.shape}"
        )
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"unknown output format {output_format!r}")
    settings = OUTPUT_FORMATS[output_format]
    if settings["lossy"] != (bitrate_kbps is not None):
        raise ValueError(
            f"output format {output_format} needs a bitrate if and only if it is lossy, "
            f"got bitrate_kbps={bitrate_kbps}"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)

    cmd = [find_ffmpeg(), "-nostdin", "-v", "error"]
    cmd += ["-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "-"]
    cmd += ["-c:a", settings["codec"], "-sample_fmt", settings["sample_format"]]
    cmd += settings["options"]
    if bitrate_kbps is not None:
        cmd += ["-b:a", f"{int(bitrate_kbps)}k"]
    cmd += ["-fflags", "+bitexact", "-flags:a", "+bitexact", "-map_metadata", "-1"]
    cmd += ["-f", settings["muxer"], "-y", str(temporary_path)]
    try:
        result = subprocess.run(
            cmd, input=waveform.astype("<f4").tobytes(), capture_output=True, check=False
        )
        message = " ".join(result.stderr.decode(errors="replace").split())
        if result.returncode != 0 or message:
            raise RuntimeError(
                f"ffmpeg could not encode {output_path}: {message or 'unknown error'}"
            )
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return output_path
