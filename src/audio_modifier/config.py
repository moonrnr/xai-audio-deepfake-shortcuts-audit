"""Settings of audio-modifier: every value an output file or a report row depends on.

Any change here that can change an output file (a format, a codec setting) or the report (a
column, a placeholder) needs a new version in __init__.py and an entry in CHANGELOG.md.
"""

from xai_audio_deepfake_shortcuts_audit.features.config import FRAME_MS, HOP_MS, THRESHOLD_DB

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

# full scale: a modification that changes sample values (VALUE_CHANGING_MODIFICATIONS) must
# keep them inside [-1, 1] also with float output (wav-float), so FLAC 16-bit and WAV float
# inputs are treated the same way; identity and trim only copy or cut samples, so for them only
# the range of the output format applies
FULL_SCALE_RANGE = (-1.0, 1.0)
VALUE_CHANGING_MODIFICATIONS = ["gain", "lowpass", "resample"]

# output formats: file extension, ffmpeg muxer, ffmpeg codec, ffmpeg sample format, extra
# ffmpeg options, the range of sample values the format stores without clipping (None: no
# limit, float output) and whether it is lossy (then encode_audio needs a bitrate); "wav16"
# can only be reached with --output-format original (a WAV 16-bit PCM input), "mp3" with
# --codec mp3 or with original on an MP3 input, "aac" only with --codec aac
OUTPUT_FORMATS = {
    "flac16": {
        "extension": ".flac",
        "muxer": "flac",
        "codec": "flac",
        "sample_format": "s16",
        "options": [],
        "range": PCM_16_RANGE,
        "lossy": False,
    },
    "flac24": {
        "extension": ".flac",
        "muxer": "flac",
        "codec": "flac",
        "sample_format": "s32",
        "options": ["-bits_per_raw_sample", "24"],
        "range": PCM_24_RANGE,
        "lossy": False,
    },
    "wav16": {
        "extension": ".wav",
        "muxer": "wav",
        "codec": "pcm_s16le",
        "sample_format": "s16",
        "options": [],
        "range": PCM_16_RANGE,
        "lossy": False,
    },
    "wav-float": {
        "extension": ".wav",
        "muxer": "wav",
        "codec": "pcm_f32le",
        "sample_format": "flt",
        "options": [],
        "range": None,
        "lossy": False,
    },
    "mp3": {
        "extension": ".mp3",
        "muxer": "mp3",
        "codec": "libmp3lame",
        "sample_format": "fltp",
        "options": [],
        "range": FULL_SCALE_RANGE,
        "lossy": True,
    },
    "aac": {
        "extension": ".m4a",
        "muxer": "ipod",
        "codec": "aac",
        "sample_format": "fltp",
        "options": [],
        "range": FULL_SCALE_RANGE,
        "lossy": True,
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
    ("MP3", "MPEG_LAYER_III"): "mp3",  # written as MP3 again, with a warning (modify_file)
}

# lossy inputs: formats from soundfile.info and file extensions (soundfile cannot read the
# header of AAC/M4A files); "original" writes MP3 again for an MP3 input (with a warning) and
# is refused for the others; every other input is lossless, and its number of decoded samples
# must equal the frames of its header
LOSSY_FORMATS = {"MP3", "OGG"}
LOSSY_EXTENSIONS = {".mp3", ".m4a", ".aac", ".ogg", ".opus"}

# --report: placeholders instead of empty cells; read the report with
# pd.read_csv(path, na_values=REPORT_NA_VALUES)
NO_CHANGE = "NO_CHANGE"  # a parameter of a modification that was not used in this run
NONE = "NONE"  # no error, no warning
NOT_MEASURED = "NOT_MEASURED"  # a value that could not be measured because of an error
REPORT_NA_VALUES = [NO_CHANGE, NONE, NOT_MEASURED]

# --report: columns about the run and about the files
RUN_COLUMNS = [
    "timestamp_utc",
    "program_version",
    "ffmpeg_version",
    "status",
    "error",
    "warnings",
]
FILE_COLUMNS = [
    "input_path",
    "output_path",
    "modification",
    "output_format_requested",
    "output_format",
    "input_format",
    "input_subtype",
    "sample_rate_hz",
]

# --report: parameters of all planned modifications (also of the ones not added yet, so the
# header stays the same); the keyword arguments of a modification are named after these columns
PARAMETER_COLUMNS = [
    "trim_position",
    "trim_keep_s",
    "trim_threshold_db",
    "trim_frame_ms",
    "trim_hop_ms",
    "gain_db",
    "lowpass_hz",
    "lowpass_design",
    "codec",
    "bitrate_kbps",
    "resample_via_hz",
]

# parameters converted to float before a run (normalize_params), so the report always writes
# e.g. -6.0, also when a Python caller passes the int -6
FLOAT_PARAMETERS = [
    "gain_db",
    "trim_keep_s",
    "trim_threshold_db",
    "trim_frame_ms",
    "trim_hop_ms",
    "lowpass_hz",
    "resample_via_hz",
    "bitrate_kbps",
]

# parameters of each modification, in this order (normalize_params refuses any other one); a
# parameter without a value in PARAMETER_DEFAULTS is required
MODIFICATION_PARAMETERS = {
    "identity": [],
    "gain": ["gain_db"],
    "trim": ["trim_position", "trim_keep_s", "trim_threshold_db", "trim_frame_ms", "trim_hop_ms"],
    "lowpass": ["lowpass_hz", "lowpass_design"],
    "resample": ["resample_via_hz"],
    "codec": ["codec", "bitrate_kbps"],
}

# --lowpass: the default design (a name of LOWPASS_DESIGNS below): a standard linear-phase FIR
# low-pass (no shift or distortion in time) that cut closest to the cut-off in notebook 11a
DEFAULT_LOWPASS_DESIGN = "fir_kaiser_200"

# default values, filled in by normalize_params so the report shows the values actually used;
# the silence settings of --trim are the stage 2 settings (features/config.py)
PARAMETER_DEFAULTS = {
    "trim_keep_s": 0.0,
    "trim_threshold_db": THRESHOLD_DB,
    "trim_frame_ms": FRAME_MS,
    "trim_hop_ms": HOP_MS,
    "lowpass_design": DEFAULT_LOWPASS_DESIGN,
}

# --trim: which side(s) of the recording to trim
TRIM_POSITIONS = ["start", "end", "both"]

# --lowpass-design: the named filter designs (all compared in notebook 11a). Every design is
# zero-phase, and the complete filter attenuates by at least stop_atten_db from lowpass_hz up
# to the Nyquist frequency (design_lowpass); a change of a design is a new version
LOWPASS_DESIGNS = {
    "fir_kaiser_200": {"type": "fir_kaiser", "stop_atten_db": 80.0, "transition_hz": 200.0},
    "butterworth_8": {"type": "butterworth", "order": 8, "stop_atten_db": 80.0},
    "butterworth_16": {"type": "butterworth", "order": 16, "stop_atten_db": 80.0},
    "chebyshev2_8": {"type": "chebyshev2", "order": 8, "stop_atten_db": 80.0},
    "elliptic_6": {"type": "elliptic", "order": 6, "pass_ripple_db": 0.1, "stop_atten_db": 80.0},
}

# --lowpass: the design dictionary of the default (limit_bandwidth with design=None)
LOWPASS_DESIGN = LOWPASS_DESIGNS[DEFAULT_LOWPASS_DESIGN]

# --lowpass: keys of a design besides "type" and "stop_atten_db", per type
LOWPASS_DESIGN_KEYS = {
    "butterworth": ["order"],
    "chebyshev2": ["order"],
    "elliptic": ["order", "pass_ripple_db"],
    "fir_kaiser": ["transition_hz"],
}

# --lowpass: seconds of zeros added on each side before an IIR filter runs forwards and
# backwards (outside the recording counts as digital silence); the impulse response must die
# out within it (check_lowpass_design)
LOWPASS_PAD_S = 1.0

# --resample-via: resampling method of librosa.resample for both directions (16 kHz -> HZ ->
# 16 kHz); given explicitly, so a change of librosa's default cannot change an output silently
RESAMPLE_RES_TYPE = "soxr_hq"

# --codec: the codecs (keys of OUTPUT_FORMATS: libmp3lame in .mp3, ffmpeg's native aac in
# .m4a), always 16 kHz mono with a constant bitrate (-b:a); the output file is the encoded
# file itself
CODECS = ["mp3", "aac"]

# --codec mp3: the only MP3 bitrates at 16 kHz (MPEG-2 layer III), in kbps
MP3_BITRATES_KBPS = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]

# --codec aac: whole kbps from 8 (the lowest MP3 rate) to 96, the most an AAC frame of 1024
# samples can carry at 16 kHz mono (6144 bits per channel: 6144 * 16000 / 1024 = 96000 b/s);
# above it ffmpeg's aac encoder clamps the bitrate with a warning
AAC_BITRATE_RANGE_KBPS = (8, 96)

# --report: features measured with the functions and settings of stage 2 (features/config.py),
# with the same names as in the feature table of notebook 09; each one is written twice, before
# the modification (input) and after it (output file decoded again)
SILENCE_SUFFIX = f"{THRESHOLD_DB:+.0f}dB"
FEATURE_NAMES = [
    "num_samples",
    "duration_s",
    f"leading_silence_s_{SILENCE_SUFFIX}",
    f"trailing_silence_s_{SILENCE_SUFFIX}",
    "average_loudness_dbfs",
    "bandwidth_hz",
]
FEATURE_COLUMNS = [f"{name}_{when}" for name in FEATURE_NAMES for when in ["before", "after"]]

# --report: all columns, always in this order
REPORT_COLUMNS = RUN_COLUMNS + FILE_COLUMNS + PARAMETER_COLUMNS + FEATURE_COLUMNS
