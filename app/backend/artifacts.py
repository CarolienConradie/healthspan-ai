"""The artifact files the API needs at runtime, as one list.

Three consumers need to agree on this and had drifted apart: the readiness
report in ``main.ready``, the 503 guards on the model-backed routes, and the
Docker image that has to actually ship the files.

The drift was not theoretical. ``inference.reference_distribution`` reads the
sex-specific calibrated test probabilities on every ``/api/predict`` call, but
they were matched by the ``artifacts/models/*_test_prob.npy`` pattern in
``.dockerignore`` — written to keep the *training* probability dumps out of the
image — so the deployed container had the models and not the distributions.
``/api/ready`` did not list them either, so it reported the deployment healthy
while predict returned a 500. Nothing in CI covered the gap, because CI builds
the image with no artifacts at all, where the route correctly degrades to 503.

Paths are repo-relative, which is what the Docker build context holds and what
the CI check compares against. The API resolves the same files through
``src.utils.paths`` so ``ARTIFACTS_DIR`` still relocates them.
"""

from __future__ import annotations

# Loaded on the model-backed read routes.
REPORT_FILES: tuple[str, ...] = ("reports/eda/eda_summary.json",)
EXPLAINABILITY_FILES: tuple[str, ...] = ("artifacts/explainability/global_importance.json",)
MODEL_FILES: tuple[str, ...] = (
    "artifacts/models/train_summary.json",
    "artifacts/models/metrics.json",
    "artifacts/models/fairness_report.csv",
    # The deployed estimators, and the inputs /api/predict needs alongside
    # them: the held-out probabilities that place a prediction in the
    # population, and the background sets the SHAP explainer is built on.
    "artifacts/models/logistic_female_calibrated.joblib",
    "artifacts/models/logistic_male_calibrated.joblib",
    # The uncalibrated per-sex fits. Not the served estimator, but the SHAP
    # LinearExplainer is built on one of them for every /api/predict, so they
    # are as load-bearing as the calibrated pair. Omitting them reproduced the
    # original bug on a new file: readiness healthy, CI green, predict 503.
    "artifacts/models/logistic_female.joblib",
    "artifacts/models/logistic_male.joblib",
    "artifacts/models/logistic_female_calibrated_test_prob.npy",
    "artifacts/models/logistic_male_calibrated_test_prob.npy",
    "artifacts/models/X_test_female.parquet",
    "artifacts/models/X_test_male.parquet",
)

RUNTIME_FILES: tuple[str, ...] = REPORT_FILES + EXPLAINABILITY_FILES + MODEL_FILES
