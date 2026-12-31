"""Exercise the export demo's ONNX batching and CTC decoding without model weights."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

for package in ("torch", "librosa", "jieba", "kaldi_native_fbank", "onnxruntime"):
    pytest.importorskip(package)
from utils.frontend import WavFrontend
from utils.model_bin import SenseVoiceSmallONNX


def make_model():
    model = SenseVoiceSmallONNX.__new__(SenseVoiceSmallONNX)
    model.batch_size = 2
    model.blank_id = 0
    model.frontend = SimpleNamespace(opts=SimpleNamespace(frame_opts=SimpleNamespace(samp_freq=16000)))
    model.load_data = lambda rows, fs: rows
    model.extract_feat = lambda rows: (np.array(rows), np.array(rows, dtype=np.int32))

    def infer(rows, lengths, language, textnorm):
        # Token 9 is padding. Repeated labels separated by a blank should survive.
        tokens = [[row, row, 0, row, 9] for row in rows]
        return np.eye(10, dtype=np.float32)[tokens], np.array([4, 2][:len(rows)])

    model.infer = Mock(side_effect=infer)
    return model


def test_short_clips_keep_their_slots_and_query_ids():
    model = SenseVoiceSmallONNX.__new__(SenseVoiceSmallONNX)
    model.frontend = WavFrontend(lfr_m=7, lfr_n=6, dither=0)
    model.batch_size = 3
    model.blank_id = 0
    model.load_data = lambda sizes, fs: [np.zeros(n, dtype=np.float32) for n in sizes]
    logits = np.eye(4, dtype=np.float32)[[[1], [2]]]
    model.infer = Mock(return_value=(logits, np.array([1, 1])))
    sizes = [400, 399, 1600, 0, 399]
    language = [3, 0, 4, 11, 3]
    textnorm = [14, 14, 15, 15, 14]
    assert model(sizes, language, textnorm) == [[1], [], [2], [], []]
    model.infer.assert_called_once()
    feats, lengths, langs, norms = model.infer.call_args.args
    assert feats.shape[0] == 2 and all(lengths > 0)
    assert langs.tolist() == [3, 4]
    assert norms.tolist() == [14, 15]

    model.infer.reset_mock()
    tokenizer = SimpleNamespace(tokens2text=lambda ids: str(ids[0]))
    assert model([0, 399], [0], [15], tokenizer=tokenizer) == ["", ""]
    model.infer.assert_not_called()


def test_all_rows_use_their_own_ctc_length():
    model = make_model()
    result = model([1, 2, 3], [0], [15])
    assert result == [[1, 1], [2], [3, 3]]
    tokenizer = SimpleNamespace(tokens2text=lambda ids: "".join(map(str, ids)))
    assert model([1, 2, 3], [0], [15], tokenizer=tokenizer) == ["11", "2", "33"]


@pytest.mark.parametrize("language,textnorm", [
    ([3, 4, 11], [15]),
    ([0], [14, 15, 14]),
    ([3, 4, 11], [14, 15, 14]),
])
def test_query_rows_follow_the_current_batch(language, textnorm):
    model = make_model()
    model([1, 2, 3], language, textnorm)
    assert model.infer.call_count == 2
    for start, call in zip((0, 2), model.infer.call_args_list):
        for tags, sent in zip((language, textnorm), call.args[2:]):
            assert sent.dtype == np.int32
            expected = tags * 3 if len(tags) == 1 else tags
            assert sent.tolist() == expected[start:start + 2]


@pytest.mark.parametrize("name", ["language", "textnorm"])
def test_wrong_query_count_fails_before_inference(name):
    model = make_model()
    tags = {"language": [0], "textnorm": [15]}
    tags[name] *= 2
    with pytest.raises(ValueError, match=name):
        model([1, 2, 3], **tags)
    model.infer.assert_not_called()


def test_load_data_accepts_arrays_paths_and_mixed_batches():
    model = SenseVoiceSmallONNX.__new__(SenseVoiceSmallONNX)
    wav_a = np.zeros(400, dtype=np.float32)
    wav_b = np.ones(800, dtype=np.float32)
    loaded = np.full(600, 0.5, dtype=np.float32)

    with patch("utils.model_bin.librosa.load", return_value=(loaded, 16000)) as mock_load:
        out_arrays = model.load_data([wav_a, wav_b], fs=16000)
        assert len(out_arrays) == 2 and out_arrays[0] is wav_a and out_arrays[1] is wav_b
        mock_load.assert_not_called()

        single_path = Path("clip.wav")
        out_path = model.load_data(single_path, fs=16000)
        assert len(out_path) == 1 and out_path[0] is loaded
        mock_load.assert_called_once_with("clip.wav", sr=16000)

        mock_load.reset_mock()
        mixed = model.load_data([wav_a, Path("a.wav"), "b.wav", wav_b], fs=16000)
        assert len(mixed) == 4
        assert mixed[0] is wav_a and mixed[1] is loaded and mixed[2] is loaded and mixed[3] is wav_b
        assert [c.args for c in mock_load.call_args_list] == [("a.wav",), ("b.wav",)]
        assert all(c.kwargs == {"sr": 16000} for c in mock_load.call_args_list)

        assert model.load_data([], fs=16000) == []


@pytest.mark.parametrize("bad_input", [123, None, [np.zeros(8, dtype=np.float32), 123]])
def test_load_data_rejects_invalid_inputs_and_list_items(bad_input):
    model = SenseVoiceSmallONNX.__new__(SenseVoiceSmallONNX)
    with patch("utils.model_bin.librosa.load") as mock_load:
        with pytest.raises(TypeError):
            model.load_data(bad_input, fs=16000)
        mock_load.assert_not_called()


def test_call_batches_in_memory_waveforms():
    model = SenseVoiceSmallONNX.__new__(SenseVoiceSmallONNX)
    model.frontend = WavFrontend(lfr_m=7, lfr_n=6, dither=0)
    model.batch_size = 2
    model.blank_id = 0
    logits = np.eye(4, dtype=np.float32)[[[1], [2]]]
    model.infer = Mock(return_value=(logits, np.array([1, 1])))

    clips = [np.zeros(1600, dtype=np.float32), np.zeros(1600, dtype=np.float32)]
    assert model(clips, [3, 4], [14, 15]) == [[1], [2]]
    model.infer.assert_called_once()
