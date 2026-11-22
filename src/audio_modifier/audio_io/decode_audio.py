import subprocess
from pathlib import Path

import numpy as np

from audio_modifier.audio_io.find_ffmpeg import find_ffmpeg


def decode_audio(path: str | Path) -> np.ndarray:
    """Decode an audio file with ffmpeg to float32 at its own sample rate and with its own
    channels (no -ar and no -ac, so nothing is resampled or mixed).

    :param path: Path to a mono audio file.
    :returns: 1-D float32 array, values in [-1, 1) for integer input.
    :raises FileNotFoundError: If the file or ffmpeg cannot be found.
    :raises RuntimeError: If ffmpeg fails, prints an error (it can skip a damaged part, print
        an error and still exit with 0) or decodes no audio.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"input file not found: {path}")

    cmd = [find_ffmpeg(), "-nostdin", "-v", "error", "-i", str(path)]
    cmd += ["-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    result = subprocess.run(cmd, capture_output=True, check=False)
    message = " ".join(result.stderr.decode(errors="replace").split())
    if result.returncode != 0 or message:
        raise RuntimeError(f"ffmpeg could not decode {path}: {message or 'unknown error'}")

    waveform = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32)
    if waveform.size == 0:
        raise RuntimeError(f"no audio decoded from {path}")
    return waveform
