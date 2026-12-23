"""NEO JASP Survival module (`jaspSurvivalNeo`)."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import jasp

from .nonparametric import non_parametric_survival_analysis
from .parametric import parametric_survival_analysis
from .parametric_mixture import parametric_mixture_survival_analysis
from .recurrent_events import recurrent_event_analysis
from .semiparametric import semi_parametric_survival_analysis

_UI_DIR = Path(str(files("jasp_survival") / "jaspSurvivalNeo"))

MODULE = jasp.JaspModule(
    name="jaspSurvivalNeo",
    version="0.1.0",
    analyses={
        "NonParametricSurvivalAnalysis": non_parametric_survival_analysis,
        "SemiParametricSurvivalAnalysis": semi_parametric_survival_analysis,
        "ParametricSurvivalAnalysis": parametric_survival_analysis,
        "ParametricMixtureSurvivalAnalysis": parametric_mixture_survival_analysis,
        "RecurrentEventAnalysis": recurrent_event_analysis,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = ["MODULE"]
