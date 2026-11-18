# Reproduce HealthSpan AI from zero, or from wherever you stopped.
#
# The pipeline was previously 15 console scripts whose only ordering was the
# order they appeared in the README. That is a dependency graph kept in a
# human's head: it works until someone reruns one stage and forgets which four
# downstream artifacts just went stale.
#
# These are real file targets, so make skips what is already current and
# rebuilds only what an edit actually invalidated. `make -n all` prints the
# plan without running it, which is also the clearest statement of the DAG.
#
#> make all          rebuild everything that is out of date
#> make -n all       show what would run, and in what order
#> make data         download + validate + clean + merge
#> make models       train through to the model card
#> make static-data  export the API's read responses for the static demo
#> make check        lint, backend tests, frontend tests and build
#> make clean        remove derived artifacts (keeps the raw download)
#> make distclean    also remove the ~300 MB raw NHANES download
#
# The full build needs the NHANES download (~300 MB) and is therefore a local
# target: CI has neither the data nor the trained models, and runs `make check`
# instead.
#
# Staleness is by file timestamp, which is make's contract and is deliberately
# conservative: editing a docstring in src/data/merge.py marks the dataset out
# of date even though the output cannot change. That is the right default —
# the alternative is deciding for yourself which edits were cosmetic — but when
# you are certain an edit was cosmetic, `touch` the target to accept it:
#
#   touch data/processed/analytical_dataset.parquet
#
# `make -n all` is the way to find out what a given edit invalidated before
# spending the time.

PY := python
DATA := data/processed/analytical_dataset.parquet
ARTIFACTS := artifacts/models
REPORTS := reports
EXPLAIN := artifacts/explainability

# Config and feature code invalidate everything downstream of the dataset.
CONFIG := configs/pipeline.yaml configs/variables.yaml
FEATURES := src/features/build_features.py
SPLITS := src/models/splits.py $(FEATURES)

.PHONY: all data analysis models static-data app check clean distclean help

all: models $(REPORTS)/model_cards/model_cards.md static-data

help:
	@sed -n 's/^#> //p' $(MAKEFILE_LIST)

# ---------------------------------------------------------------- data

data: $(DATA)

$(DATA): $(CONFIG) src/data/build_dataset.py src/data/clean.py src/data/merge.py \
         src/data/validate.py src/data/download.py src/data/medications.py
	healthspan-build

# ------------------------------------------------------------ analysis

analysis: $(REPORTS)/eda/eda_summary.json $(REPORTS)/eda/adjusted_model_female.csv \
          $(REPORTS)/eda/imputation_summary.json $(REPORTS)/eda/treatment_gap.json

# The EDA summary now also carries the Rao-Wu replicate variance, so it depends
# on the replicate machinery as well as the EDA code.
$(REPORTS)/eda/eda_summary.json: $(DATA) src/analysis/run_eda.py src/analysis/eda.py \
                                 src/analysis/survey.py src/models/replicates.py
	healthspan-eda

$(REPORTS)/eda/adjusted_model_female.csv: $(DATA) src/analysis/run_stats.py \
                                          src/analysis/stats.py src/analysis/evalue.py \
                                          src/analysis/ranking.py
	healthspan-stats

$(REPORTS)/eda/imputation_summary.json: $(DATA) src/analysis/run_sensitivity.py \
                                        src/analysis/imputation.py
	healthspan-sensitivity

$(REPORTS)/eda/treatment_gap.json: $(DATA) src/analysis/treatment_gap.py
	healthspan-treatment-gap

# -------------------------------------------------------------- models

models: $(ARTIFACTS)/metrics.json $(ARTIFACTS)/sex_models_metrics.json \
        $(ARTIFACTS)/fairness_report.csv $(ARTIFACTS)/temporal_metrics.json \
        $(EXPLAIN)/global_importance.json $(ARTIFACTS)/replicates_female.npz \
        $(ARTIFACTS)/transport_metrics.json \
        app/frontend/src/model/female.json

$(ARTIFACTS)/train_summary.json: $(DATA) $(SPLITS) src/models/train.py
	healthspan-train

$(ARTIFACTS)/sex_models_metrics.json: $(ARTIFACTS)/train_summary.json \
                                      src/models/sex_models.py src/models/threshold.py
	healthspan-sex-models

$(ARTIFACTS)/metrics.json: $(ARTIFACTS)/train_summary.json src/models/evaluate.py \
                           src/models/uncertainty.py src/models/threshold.py
	healthspan-evaluate

# Calibration reads the pooled fits and is a prerequisite of the model card's
# calibrated-metrics block.
$(ARTIFACTS)/calibrated_metrics.json: $(ARTIFACTS)/train_summary.json src/models/calibrate.py
	healthspan-calibrate

$(EXPLAIN)/global_importance.json: $(ARTIFACTS)/sex_models_metrics.json src/models/explain.py
	healthspan-explain

# Fairness is scored at the deployed cut-off, so it depends on the sex models'
# metrics file (which carries that cut-off), not merely on the fitted models.
$(ARTIFACTS)/fairness_report.csv: $(ARTIFACTS)/sex_models_metrics.json \
                                  src/models/fairness.py src/models/calibration_metrics.py
	healthspan-fairness

$(ARTIFACTS)/temporal_metrics.json: $(DATA) $(SPLITS) src/models/temporal.py
	healthspan-temporal

$(ARTIFACTS)/replicates_female.npz: $(ARTIFACTS)/sex_models_metrics.json \
                                    src/models/intervals.py src/models/replicates.py
	healthspan-intervals

# Transport reads the dataset directly (it needs the 2021-2023 rows, which the
# analytic split excludes) rather than any trained artifact.
$(ARTIFACTS)/transport_metrics.json: $(DATA) $(FEATURES) src/models/transport.py \
                                     src/data/crosswalk.py
	healthspan-transport

# The browser-scoring weights and their parity fixtures. Committed, unlike the
# artifacts they come from, because the frontend has to build without them.
app/frontend/src/model/female.json: $(ARTIFACTS)/sex_models_metrics.json \
                                    src/models/export_web.py $(FEATURES)
	healthspan-export-web

# The card reads every artifact above, so it is last and depends on all of them.
$(REPORTS)/model_cards/model_cards.md: $(ARTIFACTS)/metrics.json \
                                       $(ARTIFACTS)/sex_models_metrics.json \
                                       $(ARTIFACTS)/calibrated_metrics.json \
                                       $(ARTIFACTS)/fairness_report.csv \
                                       $(ARTIFACTS)/temporal_metrics.json \
                                       $(REPORTS)/eda/eda_summary.json \
                                       src/models/model_card.py
	healthspan-model-card

# --------------------------------------------------------- static demo

# Every read-only API response, as JSON the static frontend serves instead of
# an API (npm run build:static). Committed, like the browser-scoring weights,
# because Vercel cannot regenerate it without the data. The prerequisites are
# everything the read routes open; `--check` in CI covers the code side.
STATIC := app/frontend/public/data/manifest.json

static-data: $(STATIC)

$(STATIC): $(DATA) $(CONFIG) $(REPORTS)/eda/eda_summary.json \
           $(REPORTS)/eda/adjusted_model_female.csv $(REPORTS)/eda/treatment_gap.json \
           $(ARTIFACTS)/train_summary.json $(ARTIFACTS)/metrics.json \
           $(ARTIFACTS)/sex_models_metrics.json $(ARTIFACTS)/temporal_metrics.json \
           $(ARTIFACTS)/fairness_report.csv $(EXPLAIN)/global_importance.json \
           $(wildcard app/backend/*.py)
	$(PY) -m app.backend.static_export

# ----------------------------------------------------------------- app

app:
	$(PY) -m uvicorn app.backend.main:app --port 8001

# --------------------------------------------------------------- check

check:
	ruff check src/ app/ tests/
	$(PY) -m app.backend.static_export --check
	pytest tests -q -p no:warnings --cov=src --cov=app --cov-fail-under=45
	cd app/frontend && npm run lint && npm test && npm run build

# --------------------------------------------------------------- clean

clean:
	rm -rf artifacts/models artifacts/explainability
	rm -f $(DATA) data/processed/*.json
	rm -rf data/interim

distclean: clean
	rm -rf data/raw data/external
