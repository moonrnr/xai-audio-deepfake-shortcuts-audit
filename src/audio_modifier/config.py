"""Settings of audio-modifier: every value an output file depends on.

Any change here that can change an output file (a format, a codec setting) needs a new version
in __init__.py and an entry in CHANGELOG.md.
"""

# the only sample rate accepted: all datasets of the project are stored at 16 kHz; the program
# never resamples
SAMPLE_RATE_HZ = 16000

# the only number of channels accepted: the program never mixes channels
CHANNELS = 1

# lowest and highest float32 sample value an integer format stores without clipping: the
# integer range divided by 2**15 (16 bit) or 2**23 (24 bit), so -1 is the lowest integer and
# 1 itself is already outside; ffmpeg would clip anything outside without a warning
PCM_16_RANGE = (-1.0, 32767 / 32768)
PCM_24_RANGE = (-1.0, (2**23 - 1) / 2**23)

# output formats: file extension, ffmpeg muxer, ffmpeg codec, ffmpeg sample format, extra
# ffmpeg options and the range of sample values the format stores without clipping (None: no
# limit, float output); "wav16" can only be reached with --output-format original (a WAV
# 16-bit PCM input)
OUTPUT_FORMATS = {
    "flac16": {
        "extension": ".flac",
        "muxer": "flac",
        "codec": "flac",
        "sample_format": "s16",
        "options": [],
        "range": PCM_16_RANGE,
    },
    "flac24": {
        "extension": ".flac",
        "muxer": "flac",
        "codec": "flac",
        "sample_format": "s32",
        "options": ["-bits_per_raw_sample", "24"],
        "range": PCM_24_RANGE,
    },
    "wav16": {
        "extension": ".wav",
        "muxer": "wav",
        "codec": "pcm_s16le",
        "sample_format": "s16",
        "options": [],
        "range": PCM_16_RANGE,
    },
    "wav-float": {
        "extension": ".wav",
        "muxer": "wav",
        "codec": "pcm_f32le",
        "sample_format": "flt",
        "options": [],
        "range": None,
    },
}

# values of --output-format that the user can choose
OUTPUT_FORMAT_CHOICES = ["original", "flac16", "flac24", "wav-float"]

# inputs supported by "original": (format, subtype) from soundfile.info -> output format
ORIGINAL_FORMATS = {
    ("FLAC", "PCM_16"): "flac16",
    ("FLAC", "PCM_24"): "flac24",
    ("WAV", "PCM_16"): "wav16",
    ("WAV", "FLOAT"): "wav-float",
    ("WAVEX", "PCM_16"): "wav16",
    ("WAVEX", "FLOAT"): "wav-float",
}

# lossy inputs: formats from soundfile.info and file extensions (soundfile cannot read the
# header of AAC/M4A files); "original" for them will be added with --codec; every other input
# is lossless, and its number of decoded samples must equal the frames of its header
LOSSY_FORMATS = {"MP3", "OGG"}
LOSSY_EXTENSIONS = {".mp3", ".m4a", ".aac", ".ogg", ".opus"}
