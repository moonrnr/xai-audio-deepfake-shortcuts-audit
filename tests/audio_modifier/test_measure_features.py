import math

from report_helpers import write_speech_like

from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.config import FEATURE_NAMES
from audio_modifier.report.measure_features import measure_features
from xai_audio_deepfake_shortcuts_audit.features.extract_file_features import (
    extract_file_features,
)


def test_measure_features_same_as_stage_2(tmp_path):
    """The same values as extract_file_features (stage 2) for the same file."""
    path = write_speech_like(tmp_path / "a.flac")
    waveform = decode_audio(path)

    features = measure_features(waveform, 16000, path)
    stage_2 = extract_file_features(path)

    assert list(features) == FEATURE_NAMES
    assert features["num_samples"] == 16000
    assert stage_2["error"] == ""
    for name in FEATURE_NAMES[1:]:
        assert features[name] == stage_2[name], name
    assert features["leading_silence_s_-30dB"] > 0.2
    assert not math.isnan(features["bandwidth_hz"])
