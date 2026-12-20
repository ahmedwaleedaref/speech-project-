"""Cut & Merge on synthetic frame scores: hysteresis, min-cut placement, decision stage, merging."""

import numpy as np

from asrx.cut_merge import Segment, binarize, chunk_audio, cut_and_merge, hysteresis_with_min_cut, merge
from asrx.vad import FrameScores

STEP = 0.02  # 20 ms frames


def scores_from(spans: list[tuple[float, float, float]], duration: float, base: float = 0.0) -> FrameScores:
    """Frame scores equal to ``base`` except value ``v`` on each (start, end, v) span."""
    t = STEP / 2 + STEP * np.arange(int(duration / STEP))
    p = np.full(len(t), base, dtype=np.float32)
    for s, e, v in spans:
        p[(t >= s) & (t < e)] = v
    return FrameScores(probs=p, step=STEP, offset=STEP / 2)


def test_hysteresis_keeps_dips_above_offset():
    p = np.array([0, 0.9, 0.5, 0.5, 0.9, 0.2, 0.5, 0.9, 0.1], dtype=np.float32)
    # 0.5 is between offset (0.377) and onset (0.767): it continues a segment but never starts one
    assert hysteresis_with_min_cut(p, 0.767, 0.377, max_len=100) == [(1, 5), (7, 8)]


def test_rise_above_offset_only_does_not_start_a_segment():
    p = np.array([0.1, 0.6, 0.7, 0.6, 0.1], dtype=np.float32)
    assert hysteresis_with_min_cut(p, 0.767, 0.377, max_len=100) == []


def test_min_cut_lands_on_the_lowest_score_in_the_second_half():
    # 70 s of continuous speech with dips: one at 20 s (inside [15, 30]), a deeper one at 5 s (outside)
    sc = scores_from([(0, 70, 0.95), (4.98, 5.02, 0.40), (19.98, 20.02, 0.60)], 70)
    segs = binarize(sc, max_dur=30.0)
    assert abs(segs[0].start - 0.01) < 1e-6
    assert abs(segs[0].end - 19.99) < 0.03  # cut at the 20 s dip, not the deeper 5 s one
    assert all(s.duration <= 30.0 + 1e-6 for s in segs)
    assert abs(segs[-1].end - 69.99) < 1e-6


def test_min_cut_without_dips_cuts_inside_the_allowed_window():
    sc = scores_from([(0, 100, 0.95)], 100)
    segs = binarize(sc, max_dur=30.0)
    for s in segs[:-1]:
        assert 15.0 - 1e-6 <= s.duration <= 30.0 + 1e-6
    # consecutive cuts leave no gap and the gap-filling step must not re-join them
    assert all(abs(a.end - b.start) < 1e-9 for a, b in zip(segs, segs[1:]))


def test_decision_stage_fills_short_gaps_and_drops_blips():
    sc = scores_from([(1.0, 2.0, 0.9), (2.04, 3.0, 0.9), (5.0, 5.08, 0.9), (7.0, 8.0, 0.9)], 10)
    segs = binarize(sc, min_duration_on=0.136, min_duration_off=0.067)
    # the 40 ms gap at 2.0 s is filled; the 80 ms blip at 5 s is dropped
    # a segment ends at the first frame below offset (pyannote convention)
    assert [(round(s.start, 2), round(s.end, 2)) for s in segs] == [(1.01, 3.01), (7.01, 8.01)]


def test_merge_respects_tau():
    segs = [Segment(0, 5), Segment(6, 12), Segment(13, 29), Segment(31, 40), Segment(41, 70)]
    assert [(c.start, c.end) for c in merge(segs, tau=30)] == [(0, 29), (31, 40), (41, 70)]
    assert [(c.start, c.end) for c in merge(segs, tau=15)] == [(0, 12), (13, 29), (31, 40), (41, 70)]
    assert [len(c.segments) for c in merge(segs, tau=30)] == [3, 1, 1]


def test_cut_and_merge_chunks_never_exceed_30s():
    rng = np.random.default_rng(0)
    p = np.clip(rng.normal(0.8, 0.25, size=int(600 / STEP)), 0, 1).astype(np.float32)
    sc = FrameScores(probs=p, step=STEP, offset=STEP / 2)
    vad_cfg = {"onset": 0.767, "offset": 0.377, "min_duration_on": 0.136, "min_duration_off": 0.067}
    for tau in (15, 30):
        chunks = cut_and_merge(sc, vad_cfg, {"max_dur": 30.0, "merge_tau": tau})
        assert chunks and all(c.duration <= 30.0 + 1e-6 for c in chunks)
        assert all(a.end <= b.start for a, b in zip(chunks, chunks[1:]))


def test_chunk_audio_slices_the_span():
    audio = np.arange(16000 * 10, dtype=np.float32)
    chunks = merge([Segment(1.0, 2.0), Segment(2.5, 3.0)], tau=30)
    (piece,) = chunk_audio(audio, chunks)
    assert len(piece) == 32000 and piece[0] == 16000
