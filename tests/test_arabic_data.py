"""SADA and MGB-3 loader tests on small synthetic tables (no download)."""

import pandas as pd
import pytest

from asrx.data import mgb3, sada


@pytest.mark.parametrize(
    "raw, text, unclear, censored",
    [
        ("والله #يعني ما أدري", "والله يعني ما أدري", False, False),
        ("#غير_واضح قال لي كذا", "قال لي كذا", True, False),
        ("هذا *** ما يصير", "هذا ما يصير", False, True),
        ("رحت الس-- السوق / وبعدين", "رحت الس السوق وبعدين", False, False),
        ("مَرْحَباً بِكُم .", "مرحبا بكم.", False, False),
        ("كلمة_مركبة", "كلمة مركبة", False, False),
    ],
)
def test_sada_clean_text(raw, text, unclear, censored):
    c = sada.clean_text(raw)
    assert (c.text, c.unclear, c.censored) == (text, unclear, censored)


def test_sada_file_url_encodes_slashes():
    url = sada.file_url("batch_1/6k_SBA_107_0.wav")
    assert url.endswith("/sdaiancai/sada2022/batch_1%2F6k_SBA_107_0.wav")


def _train_table() -> pd.DataFrame:
    rows = []
    for f in range(12):
        show = f"show{f % 4}"
        for s in range(10):
            rows.append(dict(
                FileName=f"file{f}.wav", ShowName=show, SegmentStart=s * 10.0, SegmentLength=6.0,
                SpeakerDialect="Najdi" if f % 2 else "Hijazi", SpeakerGender="Female" if s % 3 == 0 else "Male",
                GroundTruthText="#غير_واضح" if s == 9 else "كلام عادي",
            ))
    return pd.DataFrame(rows)


def test_sample_training_respects_exclusions_targets_and_seed():
    train = _train_table()
    plan = sada.SamplePlan(hours={"Najdi": 0.05, "Hijazi": None}, female_share=0.4, seed=1)
    sel, rep = sada.sample_training(train, exclude_shows=["show0"], plan=plan)
    assert "show0" not in set(sel.ShowName)
    assert not sel.GroundTruthText.str.contains("غير_واضح").any()
    najdi = sel[sel.SpeakerDialect == "Najdi"]
    assert najdi.SegmentLength.sum() <= 0.05 * 3600 + 1e-6
    assert najdi[najdi.SpeakerGender == "Female"].SegmentLength.sum() <= 0.4 * 0.05 * 3600 + 1e-6
    # None = take everything eligible for that dialect
    pool = sada.eligible_training_rows(train, ["show0"], plan)
    assert len(sel[sel.SpeakerDialect == "Hijazi"]) == len(pool[pool.SpeakerDialect == "Hijazi"])
    assert rep.segments == len(sel) and rep.files == sel.FileName.nunique()
    again, _ = sada.sample_training(train, exclude_shows=["show0"], plan=plan)
    assert list(again.index) == list(sel.index)


def test_split_overlap_counts_shared_shows():
    a = pd.DataFrame({"ShowName": ["x", "y"], "FileName": ["1", "2"]})
    b = pd.DataFrame({"ShowName": ["y", "z"], "FileName": ["3", "4"]})
    c = pd.DataFrame({"ShowName": ["w"], "FileName": ["5"]})
    ov = sada.split_overlap({"train": a, "valid": c, "test": b})
    assert ov["shows"]["train&test"] == 1 and ov["shows"]["train&valid"] == 0 and ov["files"]["train&test"] == 0
    assert ov["n_shows"] == {"train": 2, "valid": 1, "test": 2}


def test_mgb3_clean_text_and_times():
    c = mgb3.clean_text("أنا (okay) رحت# غير_واضح ... الـبيت")
    assert c.unclear and c.text == "أنا okay رحت البيت"  # tatweel removed
    assert mgb3.clean_text(None).text == ""
    assert mgb3.segment_times("abc_def_12.5_17.25") == (12.5, 17.25)
    with pytest.raises(ValueError):
        mgb3.segment_times("no_times_here")


def test_fetch_file_retries_a_reply_that_is_not_a_zip(tmp_path, monkeypatch):
    import io
    import zipfile

    replies = [b"<html>Too Many Requests</html>"]
    good = io.BytesIO()
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("a.wav", b"RIFF....")
    replies.append(good.getvalue())

    def fake_download(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(replies.pop(0))
        return dest

    monkeypatch.setattr(sada, "download", fake_download)
    monkeypatch.setattr(sada.time, "sleep", lambda s: None)
    out = sada.fetch_file("batch_1/a.wav", tmp_path)
    assert out.read_bytes() == b"RIFF...." and not replies
    assert not (tmp_path / "batch_1" / "a.wav.zip").exists()


def test_fetch_file_reports_what_the_server_sent(tmp_path, monkeypatch):
    def fake_download(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'{"message": "rate limited"}')
        return dest

    monkeypatch.setattr(sada, "download", fake_download)
    monkeypatch.setattr(sada.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="rate limited"):
        sada.fetch_file("batch_1/b.wav", tmp_path, attempts=3)


def test_fetch_file_keeps_a_bare_wav_reply(tmp_path, monkeypatch):
    """Kaggle sends short recordings as the WAV itself, not zipped."""
    import io

    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, dtype=np.int16), 16000, format="WAV", subtype="PCM_16")
    wav = buf.getvalue()
    calls = []

    def fake_download(url, dest):
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(wav)
        return dest

    monkeypatch.setattr(sada, "download", fake_download)
    out = sada.fetch_file("batch_2/short.wav", tmp_path)
    assert len(calls) == 1 and out.read_bytes() == wav and sada.read_wav(out).shape == (1600,)
    # a truncated WAV is not accepted as complete
    (tmp_path / "t.wav").write_bytes(wav[:-10])
    assert not sada._is_complete_wav(tmp_path / "t.wav")
