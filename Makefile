# Commands per phase. GPU-heavy targets are meant for Kaggle/Colab (see notebooks/).
PY      ?= python
EN_CFG  ?= configs/en_ami.yaml
AR_CFG  ?= configs/ar_cv.yaml

.PHONY: help setup lock test test-offline smoke

help:
	@echo "Phase 0  make setup | make test | make smoke"
	@echo "Phase 1  make prepare-en | make eval-short-smoke   (full runs: notebooks/kaggle_eval_en.ipynb)"
	@echo "Phase 2  make eval-long                            (GPU; notebooks/kaggle_eval_en.ipynb)"
	@echo "Phase 3  notebooks/kaggle_train_en.ipynb"
	@echo "Phase 4  make demo | make demo-cpu"
	@echo "Phase 5  notebooks/kaggle_train_ar.ipynb, notebooks/kaggle_eval_ar.ipynb"

# ---- Phase 0 ----
setup:            ## local venv (Python 3.11) with pinned deps + editable install
	uv venv --python 3.11 .venv
	VIRTUAL_ENV=.venv uv pip install -r requirements.txt
	VIRTUAL_ENV=.venv uv pip install -e . --no-deps

lock:             ## re-resolve requirements.in and freeze the result into requirements.txt
	VIRTUAL_ENV=.venv uv pip install -r requirements.in
	VIRTUAL_ENV=.venv uv pip freeze --exclude-editable > requirements.txt

test:             ## all unit tests (CPU, no HF token needed)
	$(PY) -m pytest -q

test-offline:     ## skip tests that download anything
	$(PY) -m pytest -q -m "not network"

smoke:            ## Whisper-tiny on one public LibriSpeech clip, CPU
	$(PY) scripts/smoke_test.py

# ---- Phase 1+ (targets added as the scripts are implemented) ----
