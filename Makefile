# Simulated grasping - common workflows.
# Every target is safe to run from a fresh clone in this order.

# Windows (including Git Bash / MSYS) puts venv executables in Scripts\, not bin/.
ifeq ($(OS),Windows_NT)
  PYTHON  ?= python
  VENVBIN := Scripts
  EXE     := .exe
else
  PYTHON  ?= python3
  VENVBIN := bin
  EXE     :=
endif

VENV ?= .venv
PY   := $(VENV)/$(VENVBIN)/python$(EXE)
PIP  := $(VENV)/$(VENVBIN)/pip$(EXE)
RUFF := $(VENV)/$(VENVBIN)/ruff$(EXE)

WORKERS  ?= 4
EPISODES ?= 10000
DATA     ?= data/grasp10k
RUN      ?= runs/grasp_cnn
ABLATION ?= runs/grasp_cnn_norot
TRIALS   ?= 200

.PHONY: help install assets check baseline dataset train evaluate media report results scaling scaling-seeds scaling-variance scaling-plot test lint clean all

help:
	@echo "make install    create $(VENV) and install simgrasp (editable)"
	@echo "make assets     fetch the Franka Panda MJCF from MuJoCo Menagerie (~33 MB)"
	@echo "make check      verify the install end to end"
	@echo "make baseline   scripted-grasp success over $(TRIALS) trials"
	@echo "make dataset    collect $(EPISODES) episodes into $(DATA)"
	@echo "make train      train the grasp network into $(RUN)"
	@echo "make evaluate   seen vs held-out category success for every policy"
	@echo "make media      render the README GIF and prediction figure"
	@echo "make report     regenerate docs/results.md and the README table"
	@echo "make results    evaluate + figure + report, in one go"
	@echo "make scaling    scaling study, 6 training-set sizes (hours; see docs/scaling.md)"
	@echo "make test       run the test suite"
	@echo ""
	@echo "Override any of: WORKERS=$(WORKERS) EPISODES=$(EPISODES) DATA=$(DATA) RUN=$(RUN)"

$(VENV):
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -q --upgrade pip

install: $(VENV)
	$(PIP) install -e ".[dev]"

assets: | $(VENV)
	$(PY) scripts/fetch_assets.py

check:
	$(PY) scripts/check_install.py

baseline:
	$(PY) scripts/run_baseline.py --episodes $(TRIALS) --workers $(WORKERS)

# ANGLES>1 executes that many grasps per scene at different orientations, which
# is what gives the network contrastive evidence about angle.
ANGLES ?= 1

dataset:
	$(PY) scripts/collect_dataset.py --episodes $(EPISODES) --workers $(WORKERS) \
		--split seen --angles-per-scene $(ANGLES) --out $(DATA)

train:
	$(PY) scripts/train.py --data $(DATA) --out $(RUN)

evaluate:
	$(PY) scripts/evaluate.py --checkpoint $(RUN)/best.pt --workers $(WORKERS)

media:
	$(PY) scripts/make_media.py --gif --episodes 4 --successes-only
	$(PY) scripts/make_media.py --figure --checkpoint $(RUN)/best.pt

report:
	$(PY) scripts/make_report.py --run $(RUN)

# Everything that turns a trained checkpoint into published numbers.
# The angle step is skipped automatically if the ablation checkpoint is absent.
results:
	$(PY) scripts/run_baseline.py --episodes $(TRIALS) --workers $(WORKERS) \
		--policies oracle heuristic cnn --checkpoint $(RUN)/best.pt
	$(PY) scripts/evaluate.py --episodes $(TRIALS) --workers $(WORKERS) \
		--checkpoint $(RUN)/best.pt
	-$(PY) scripts/angle_ablation.py --checkpoints $(ABLATION)/best.pt $(RUN)/best.pt
	$(PY) scripts/make_media.py --figure --checkpoint $(RUN)/best.pt
	$(PY) scripts/make_report.py --run $(RUN) --ablation $(ABLATION)

# Scaling study (docs/scaling.md): the same network at six training-set sizes,
# then two extra training seeds at three of them. Defaults are the committed run.
SCALE_DATA  ?= data/mj18k
SCALE_OUT   ?= results/scaling/mujoco
SIZES       ?= 128 256 512 1024 2048 4096
SEED_SIZES  ?= 128 512 2048
SEEDS       ?= 1 2

scaling:
	$(PY) scripts/run_scaling.py --data $(SCALE_DATA) --out $(SCALE_OUT) --sizes $(SIZES) \
		--epochs 12 --input-size 112 --eval-episodes 1500

scaling-seeds:
	@for s in $(SEEDS); do \
		$(PY) scripts/run_scaling.py --data $(SCALE_DATA) --out $(SCALE_OUT) \
			--sizes $(SEED_SIZES) --epochs 12 --input-size 112 --eval-episodes 1500 \
			--train-seed $$s || exit 1; \
	done

scaling-variance:
	$(PY) scripts/seed_variance.py --out $(SCALE_OUT)

scaling-plot:
	$(PY) scripts/plot_scaling.py --result $(SCALE_OUT)/scaling.json --out media/scaling_curve.png

test:
	$(PY) -m pytest tests/ -q

lint:
	$(RUFF) check src scripts tests

# The whole project, end to end. Hours, not minutes.
all: install assets check baseline dataset train evaluate media

# Removes generated data and checkpoints only. Committed results and media stay.
clean:
	rm -rf $(DATA) $(RUN)
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
