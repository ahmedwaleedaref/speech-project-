# Commands per phase. GPU-heavy targets are meant for Kaggle/Colab (see notebooks/).
PY      ?= python
EN_CFG  ?= configs/en_ami.yaml
AR_CFG  ?= configs/ar_sada.yaml

.PHONY: check-access help setup lock test test-offline smoke

help:
	@echo "Phase 0  make setup | make test | make smoke"
	@echo "Phase 1  make prepare-en | make eval-short-smoke   (full runs: notebooks/kaggle_eval_en.ipynb)"
	@echo "Phase 2  make eval-long                            (GPU; notebooks/kaggle_eval_en.ipynb)"
	@echo "Phase 3  make train-smoke                         (full run: notebooks/colab_train_en.ipynb)"
	@echo "Phase 4  make demo | make demo-cpu"
	@echo "Phase 5  notebooks/kaggle_train_ar.ipynb, notebooks/kaggle_eval_ar.ipynb"

# ---- Phase 0 ----
setup:            ## local venv (Python 3.11) with pinned deps + editable install
	uv venv --python 3.11 .venv
	VIRTUAL_ENV=.venv uv pip install -r requirements.txt
	VIRTUAL_ENV=.venv uv pip install -e . --no-deps

lock:             ## re-resolve requirements.in and freeze the result into requirements.txt
	VIRTUAL_ENV=.venv uv pip install -r requirements.in
	{ echo "# Frozen with 'make lock' (uv pip freeze) on Python 3.11, $$(date +%F). Direct deps: requirements.in"; VIRTUAL_ENV=.venv uv pip freeze --exclude-editable | grep -vE "^(setuptools|pip|wheel)=="; } > requirements.txt

test:             ## all unit tests (CPU, no HF token needed)
	$(PY) -m pytest -q

test-offline:     ## skip tests that download anything
	$(PY) -m pytest -q -m "not network"

smoke:            ## Whisper-tiny on one public LibriSpeech clip, CPU
	$(PY) scripts/smoke_test.py

# ---- Phase 1 ----
.PHONY: prepare-en eval-short-smoke

prepare-en:       ## AMI long-form test set: annotations + 16 Mix-Headset meetings + references
	$(PY) scripts/prepare_en.py --config $(EN_CFG)

check-access:     ## can HF_TOKEN reach the gated pyannote models? (no download)
	.venv/bin/python scripts/check_hf_access.py

eval-short-smoke: ## 50 AMI IHM test segments, whisper-tiny, CPU (full runs: notebooks/kaggle_eval_en.ipynb)
	$(PY) scripts/eval_shortform.py --config $(EN_CFG) --models openai/whisper-tiny --mics ihm \
		--max-samples 50 --streaming --device cpu --batch-size 8 --tag smoke

# ---- Phase 2+ (targets added as the scripts are implemented) ----

# ---- Phase 3 ----
.PHONY: train-smoke

SMOKE_DIR ?= /tmp/asrx-train-smoke
train-smoke:      ## 4 steps of whisper-tiny on 32 streamed AMI segments (full run: notebooks/colab_train_en.ipynb)
	$(PY) scripts/train.py --config $(EN_CFG) --model openai/whisper-tiny --streaming --max-train-samples 32 \
		--max-eval-samples 8 --workers 2 --output-dir $(SMOKE_DIR) --runs-dir $(SMOKE_DIR)/runs --tag smoke \
		train.max_steps=4 train.eval_steps=2 train.save_steps=2 train.warmup_steps=1 \
		train.per_device_train_batch_size=4 train.per_device_eval_batch_size=4
