# scripts/

Each script takes `--config configs/<lang>.yaml` plus optional `key=value` overrides and
writes a run record to `reports/runs/`. The `Makefile` at the repo root lists the command for each phase.

| Script | Phase | Runs on | Purpose |
|---|---|---|---|
| `smoke_test.py` | 0 | laptop CPU | Whisper-tiny on one public clip; checks the install |
| `prepare_en.py` | 1 | laptop / Kaggle | download AMI long-form audio + annotations, build references |
| `prepare_ar.py` | 5 | laptop (metadata) / Colab | SADA show-disjoint training sample, valid subset, test segments + recordings; MGB-3 train/test |
| `eval_shortform.py` | 1, 3, 5 | Kaggle / Colab (smoke: CPU) | segment-level WER/CER under every normalization; Arabic: SADA + MGB-3 (4 references), loop guard on/off |
| `analyze_shortform.py` | 1, 3 | laptop CPU | repetition loops in saved predictions; greedy vs beam without loops |
| `analyze_loop_probs.py` | 1 | laptop GPU | per-repeat P(repeat) / P(stop) of looping beam outputs, with audio and with silence; loop vs greedy model score |
| `analyze_finetune.py` | 3, 5 | laptop CPU | error analysis: zero-shot vs fine-tuned on the same test segments (confusions, WER per group, loops); Arabic groups: dialect, gender, age, environment |
| `eval_longform.py` | 2, 3, 5 | Kaggle / Colab | full-meeting comparison: HF Whisper (A) vs our pipeline (B) vs `whisperx` (C) |
| `run_whisperx.py` | 2, 3 | Kaggle (own venv) | runs the official `whisperx` on the meetings for system C; imports nothing from `asrx` |
| `check_hf_access.py` | 2 | anywhere | checks that `HF_TOKEN` can reach the gated pyannote models |
| `train.py` | 3, 5 | Colab L4 (smoke: laptop) | fine-tune Whisper; `--timing-steps N` measures s/step and memory first |
| `push_model.py` | 3, 5 | Colab | push the fine-tuned model (+ CTranslate2 export) to the Hub with a card built from run records |
| `export_ct2.py` | 2, 3 | Kaggle (whisperx venv) / Colab | CTranslate2 export so `whisperx` / `faster-whisper` run the same weights |
