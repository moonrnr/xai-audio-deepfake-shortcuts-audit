import shutil

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None


def find_ffmpeg() -> str:
    """Find the ffmpeg executable, the same one load_audio uses (imageio-ffmpeg first, then a
    system ffmpeg).

    :returns: Path of the ffmpeg executable.
    :raises FileNotFoundError: If no ffmpeg can be found.
    """
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe() if imageio_ffmpeg else shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg not found: install imageio-ffmpeg or a system ffmpeg")
    return ffmpeg
