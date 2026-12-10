# Explainable STS - common commands.  `make help` lists targets.
PY ?= python
IMAGE ?= sts-explain

.PHONY: help setup data train eval explain analysis test lint app report docker docker-run clean

help:
	@echo "setup data train eval explain analysis test lint app report docker docker-run"

setup:            ## install pinned dependencies + spaCy model
	$(PY) -m pip install -r requirements.txt
	$(PY) -m spacy download en_core_web_sm

data:             ## download raw datasets and build data/processed
	$(PY) data/scripts/download.py
	$(PY) -m src.preprocessing

train:            ## baselines, HP search, final runs (3 seeds), ablations (GPU recommended)
	$(PY) -m src.training all

eval:             ## recompute every results table from saved predictions (CPU, no weights)
	$(PY) -m src.analysis

explain:          ## explanation experiments (needs checkpoints)
	$(PY) -m src.explain
	$(PY) -m src.ig_check

analysis: eval    ## error analysis + figures
	$(PY) -m src.errors

test:             ## fast offline unit tests
	$(PY) -m pytest -q tests

lint:
	$(PY) -m ruff check .

app:
	$(PY) -m streamlit run app.py

report:           ## figures + LaTeX -> report.pdf (needs latexmk or Docker)
	$(PY) report/make_figures.py
	$(PY) report/fill_readme.py
	cd report && latexmk -pdf -interaction=nonstopmode main.tex && cp main.pdf ../report.pdf

docker:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 8501:8501 $(IMAGE)

clean:
	rm -rf .pytest_cache .ruff_cache report/*.aux report/*.log report/*.bbl report/*.blg
