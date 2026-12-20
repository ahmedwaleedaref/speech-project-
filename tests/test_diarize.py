"""Word-to-speaker assignment, turn grouping and the gated-pipeline error (pyannote mocked)."""

from types import SimpleNamespace as W

import numpy as np
import pytest

from asrx import diarize
from asrx.diarize import Turn, assign_speakers, group_turns
from asrx.vad import GatedModelError


TURNS = [Turn(0.0, 5.0, "A"), Turn(4.0, 9.0, "B"), Turn(12.0, 15.0, "A")]


def test_largest_overlap_wins():
    words = [W(start=1.0, end=1.5), W(start=4.2, end=5.5), W(start=3.5, end=4.6), W(start=13.0, end=13.4)]
    # 4.2-5.5 overlaps A by 0.8 and B by 1.3; 3.5-4.6 overlaps A by 1.1 and B by 0.6
    assert assign_speakers(words, TURNS) == ["A", "B", "A", "A"]


def test_word_in_a_diarization_gap_takes_the_nearest_turn():
    words = [W(start=9.5, end=9.8), W(start=11.0, end=11.6)]  # 0.5 s after B; 0.4 s before A
    assert assign_speakers(words, TURNS) == ["B", "A"]


def test_no_turns_gives_no_speaker():
    assert assign_speakers([W(start=0, end=1)], []) == [None]


def test_overlap_summed_over_turns_of_the_same_speaker():
    turns = [Turn(0.0, 0.4, "A"), Turn(0.4, 0.5, "B"), Turn(0.5, 1.0, "A")]
    assert assign_speakers([W(start=0.0, end=1.0)], turns) == ["A"]


def test_group_turns_splits_on_speaker_change_and_long_pauses():
    words = [{"word": w, "start": s, "end": s + 0.3, "speaker": spk}
             for w, s, spk in [("hi", 0, "A"), ("there", 0.4, "A"), ("yes", 1.0, "B"), ("so", 5.0, "B")]]
    turns = group_turns(words, max_gap_s=2.0)
    assert [(t["speaker"], t["text"]) for t in turns] == [("A", "hi there"), ("B", "yes"), ("B", "so")]
    assert turns[0]["start"] == 0 and abs(turns[0]["end"] - 0.7) < 1e-9


def test_pipeline_output_and_gated_error(monkeypatch):
    import pyannote.audio
    from pyannote.core import Annotation, Segment

    ann = Annotation()
    ann[Segment(0.5, 2.0)] = "SPEAKER_00"
    ann[Segment(2.5, 3.0)] = "SPEAKER_01"

    class FakePipeline:
        def to(self, device):
            return self

        def __call__(self, file, **kw):
            assert file["sample_rate"] == 16000 and file["waveform"].shape == (1, 48000)
            return W(speaker_diarization=ann)

    monkeypatch.setattr(pyannote.audio.Pipeline, "from_pretrained", staticmethod(lambda *a, **k: FakePipeline()))
    turns = diarize.PyannoteDiarizer(token="hf_dummy")(np.zeros(48000, dtype=np.float32))
    assert turns == [Turn(0.5, 2.0, "SPEAKER_00"), Turn(2.5, 3.0, "SPEAKER_01")]

    def refuse(*a, **k):
        raise OSError("403 gated")

    monkeypatch.setattr(pyannote.audio.Pipeline, "from_pretrained", staticmethod(refuse))
    with pytest.raises(GatedModelError, match=r"https://huggingface.co/pyannote/speaker-diarization-3.1"):
        diarize.PyannoteDiarizer(token="hf_dummy")


def test_error_names_the_dependency_repo_that_refused(monkeypatch):
    import pyannote.audio

    def refuse(*a, **k):
        try:
            raise OSError("Client error '403 Forbidden' for url 'https://huggingface.co/pyannote/"
                          "speaker-diarization-community-1/resolve/main/plda/xvec_transform.npz'")
        except OSError as inner:
            raise RuntimeError("403 Client Error") from inner

    monkeypatch.setattr(pyannote.audio.Pipeline, "from_pretrained", staticmethod(refuse))
    with pytest.raises(GatedModelError, match=r"https://huggingface.co/pyannote/speaker-diarization-community-1"):
        diarize.PyannoteDiarizer(token="hf_dummy")
