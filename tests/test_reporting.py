"""Tests for the tuning search space and the generated model card.

These modules need real artifacts to run end to end, but their pure helpers —
the Optuna search space and the card's formatting — are worth pinning because a
malformed search space fails only after minutes of compute, and a card that
misformats a confidence interval silently publishes a wrong-looking number.
"""

from __future__ import annotations

import optuna
import pytest

from src.models import model_card, tune
from src.models.train import BASELINE_PARAMS, MODELS


@pytest.mark.parametrize("name", MODELS)
def test_search_space_is_valid_for_every_model(name):
    """Every model must produce usable params from a real Optuna trial."""
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    params = tune._suggest(trial, name)
    assert params
    assert all(v is not None for k, v in params.items() if k != "max_features")


def test_search_space_rejects_unknown_model():
    study = optuna.create_study(direction="maximize")
    with pytest.raises(ValueError, match="Unknown model"):
        tune._suggest(study.ask(), "not_a_model")


@pytest.mark.parametrize("name", MODELS)
def test_tuned_params_stay_compatible_with_baseline(name):
    """Tuned keys must be settable on the same estimator the baseline configures."""
    study = optuna.create_study(direction="maximize")
    suggested = tune._suggest(study.ask(), name)
    estimator = tune._model(name).named_steps["clf"]
    valid = set(estimator.get_params())
    assert set(suggested) <= valid
    assert set(BASELINE_PARAMS[name]) <= valid


def test_model_card_formats_interval():
    formatted = model_card._ci({"point": 0.8159, "lo": 0.7918, "hi": 0.8396})
    assert formatted == "0.816 [0.792–0.840]"


def test_model_card_load_missing_artifact_is_empty():
    """A missing artifact yields {} so the card degrades instead of crashing."""
    assert model_card._load("definitely_not_a_real_artifact.json") == {}


def test_model_card_covers_every_model_name():
    """Every trained model needs a display name, or the card renders a raw key."""
    assert set(MODELS) <= set(model_card._PRETTY)
