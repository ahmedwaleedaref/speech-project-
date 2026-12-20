import pytest

from asrx.data.ami import (MeetingReference, RefWord, convert_xml_word, parse_meetings_xml,
                           parse_words_xml)
from asrx.features import ami_to_training_text, filter_segments, spec_augment_config

WORDS_XML = b"""<?xml version="1.0" encoding="ISO-8859-1"?>
<nite:root nite:id="X.A.words" xmlns:nite="http://nite.sourceforge.net/">
   <w nite:id="w0" starttime="0.5" endtime="0.8">Okay</w>
   <w nite:id="w1" starttime="0.8" endtime="0.8" punc="true">,</w>
   <vocalsound nite:id="w2" starttime="0.8" endtime="1.0" type="laugh"/>
   <w nite:id="w3" starttime="1.0" endtime="1.2" trunc="true">th</w>
   <disfmarker nite:id="w4" starttime="1.2" endtime="1.2"/>
   <w nite:id="w5" starttime="1.2" endtime="1.6">L_C_D_</w>
   <w nite:id="w6" starttime="1.6" endtime="2.0">right-click</w>
   <w nite:id="w7" starttime="2.0" endtime="2.3">Mm-hmm</w>
   <w nite:id="w8">untimed</w>
</nite:root>"""

MEETINGS_XML = b"""<meetings>
  <meeting observation="X" duration="10.0">
    <speaker nxt_agent="A" global_name="MEE001"/><speaker nxt_agent="B" global_name="FEE002"/>
  </meeting>
</meetings>"""


@pytest.mark.parametrize("token, expected", [
    ("S_P_N_L_P_", ["S.", "P.", "N.", "L.", "P."]),
    ("I_D_s", ["I.", "D.", "S"]),
    ("anti-R_S_I_", ["ANTI", "R.", "S.", "I."]),
    ("right-click", ["RIGHT", "CLICK"]),
    ("Mm-hmm", ["MM-HMM"]),
    ("uh-huh", ["UH-HUH"]),
    ("know.", ["KNOW"]),
    ("don't", ["DON'T"]),
    ("", []),
])
def test_convert_xml_word(token, expected):
    assert convert_xml_word(token) == expected


def test_parse_words_xml_drops_punct_and_nonwords():
    words = parse_words_xml(WORDS_XML, "MEE001")
    assert [w.text for w in words] == ["OKAY", "TH", "L.", "C.", "D.", "RIGHT", "CLICK", "MM-HMM"]
    assert words[2].start == 1.2 and words[4].end == 1.6
    assert all(w.speaker == "MEE001" for w in words)


def test_parse_meetings_xml():
    meta = parse_meetings_xml(MEETINGS_XML)
    assert meta["X"]["duration"] == 10.0
    assert meta["X"]["agents"] == {"A": "MEE001", "B": "FEE002"}


def _overlap_meeting() -> MeetingReference:
    # A speaks 0-3 s continuously; B backchannels at 1.0-1.3 inside A's turn; A resumes at 5 s.
    w = [RefWord("I", 0.0, 1.0, "A"), RefWord("THINK", 1.0, 2.0, "A"), RefWord("SO", 2.0, 3.0, "A"),
         RefWord("YEAH", 1.0, 1.3, "B"), RefWord("OKAY", 5.0, 5.5, "A")]
    return MeetingReference("M", 6.0, sorted(w, key=lambda x: (x.start, x.end, x.speaker)))


def test_transcript_keeps_turns_intact():
    ref = _overlap_meeting()
    # word-start order would give "I THINK YEAH SO OKAY"; turn order keeps A's utterance together
    assert ref.transcript() == "I THINK SO YEAH OKAY"
    assert ref.speaker_transcripts() == {"A": "I THINK SO OKAY", "B": "YEAH"}


def test_turns_and_rttm():
    ref = _overlap_meeting()
    assert ref.turns() == [(0.0, 3.0, "A"), (1.0, 1.3, "B"), (5.0, 5.5, "A")]
    assert ref.turns(merge_gap=2.5) == [(0.0, 5.5, "A"), (1.0, 1.3, "B")]
    lines = ref.rttm().splitlines()
    assert lines[0] == "SPEAKER M 1 0.000 3.000 <NA> <NA> A <NA> <NA>"
    assert len(lines) == 3


def test_reference_roundtrip():
    ref = _overlap_meeting()
    assert MeetingReference.from_dict(ref.to_dict()).words == ref.words


# ---------------- features ----------------

@pytest.mark.parametrize("ami, target", [
    ("UM I THINK WE NEED THE S. P. STUFF I'M SURE", "Um I think we need the S. P. stuff I'm sure"),
    ("MM-HMM", "Mm-hmm"),
    ("YEAH I'LL DO IT", "Yeah I'll do it"),
    ("IT'S A TV", "It's a tv"),
])
def test_ami_to_training_text(ami, target):
    assert ami_to_training_text(ami) == target


class _FakeTokenizer:
    """Whisper-like: 4 prefix tokens + one token per word + EOS."""

    def __call__(self, texts):
        class Out:
            input_ids = [[0] * (5 + len(t.split())) for t in texts]
        return Out()


def test_filter_segments_counts_each_reason():
    durations = [1.0, 31.0, 2.0, 3.0, 29.9]
    texts = ["ok", "long audio", "w " * 500, "", "fine text"]
    keep, report = filter_segments(durations, texts, _FakeTokenizer(), max_audio_s=30, max_label_tokens=448)
    assert keep == [0, 4]
    assert (report.too_long_audio, report.too_many_tokens, report.empty_text, report.kept) == (1, 1, 1, 2)


def test_spec_augment_config():
    sa = spec_augment_config({"apply_spec_augment": True, "mask_time_prob": 0.05})
    assert sa["apply_spec_augment"] is True and sa["mask_time_prob"] == 0.05


def test_extract_meeting_wavs_writes_exact_bytes(tmp_path):
    import hashlib
    import io

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pytest
    import soundfile as sf

    from asrx.data.ami import extract_meeting_wavs

    def wav(seconds):
        buf = io.BytesIO()
        sf.write(buf, np.zeros(int(seconds * 16000), dtype=np.int16), 16000, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    rows = [{"bytes": wav(1.0), "path": "M1.Mix-Headset.wav"}, {"bytes": wav(2.0), "path": "OTHER.Mix-Headset.wav"},
            {"bytes": wav(0.5), "path": "M2.Mix-Headset.wav"}]
    parquet = tmp_path / "test-00000-of-00001.parquet"
    pq.write_table(pa.table({"audio": rows}), parquet)
    out = extract_meeting_wavs([parquet], ["M1", "M2"], "Mix-Headset", tmp_path / "audio")
    assert set(out) == {"M1", "M2"}
    assert (tmp_path / "audio" / "M1.Mix-Headset.wav").read_bytes() == rows[0]["bytes"]
    assert out["M2"]["sha256"] == hashlib.sha256(rows[2]["bytes"]).hexdigest()
    assert not (tmp_path / "audio" / "OTHER.Mix-Headset.wav").exists()
    with pytest.raises(RuntimeError, match="M3"):
        extract_meeting_wavs([parquet], ["M1", "M3"], "Mix-Headset", tmp_path / "audio2")
