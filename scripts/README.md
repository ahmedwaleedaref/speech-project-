# scripts/

Each script takes `--config configs/<lang>.yaml` plus optional `key=value` overrides and
writes a run record to `reports/runs/`. The `Makefile` at the repo root lists the command for each phase.

| Script | Phase | Runs on | Purpose |
|---|---|---|---|
| `smoke_test.py` | 0 | laptop CPU | Whisper-tiny on one public clip; checks the install |
| `prepare_en.py` | 1 | laptop / Kaggle | download AMI long-form audio + annotations, build references |
| `eval_shortform.py` | 1, 3 | Kaggle (smoke: CPU) | segment-level WER/CER, greedy vs beam, both normalizations |
| `analyze_shortform.py` | 1, 3 | laptop CPU | repetition loops in saved predictions; greedy vs beam without loops |
| `eval_longform.py` | 2, 3 | Kaggle | full-meeting comparison: HF Whisper vs our pipeline vs `whisperx` |
| `train.py` | 3, 5 | Kaggle | fine-tune Whisper-small |
| `export_ct2.py` | 3 | Kaggle / CPU | CTranslate2 export for the `whisperx` reference baseline |
