import functools
import subprocess

from audio_modifier.audio_io.find_ffmpeg import find_ffmpeg


@functools.cache
def get_ffmpeg_version() -> str:
    """Read the version of the ffmpeg executable (from ffmpeg -version); the result is kept for
    the rest of the process.

    :returns: Version text, e.g. "9.0" (the third word of the first line of ffmpeg -version).
    :raises FileNotFoundError: If ffmpeg cannot be found.
    :raises RuntimeError: If ffmpeg -version fails or prints an unexpected first line.
    """
    result = subprocess.run([find_ffmpeg(), "-version"], capture_output=True, check=False)
    words = result.stdout.decode(errors="replace").split("\n", 1)[0].split()
    if result.returncode != 0 or words[:2] != ["ffmpeg", "version"] or len(words) < 3:
        raise RuntimeError("cannot read the version of ffmpeg from ffmpeg -version")
    return words[2]
