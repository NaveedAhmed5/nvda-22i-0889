"""FROZEN decision policy.

Everything that decides *what the system does* with data lives here as code
constants: drift statistics and thresholds, window sizes, minimum sample
requirements, retraining cooldown and the promotion quality gate.

Why code and not env vars: the spec freezes "source, thresholds and quality
criteria" at submission, and requires that "runtime settings must not override
frozen decision criteria during replay". This module therefore never reads
``os.environ``; changing a value requires a commit (visible in Git history),
which is not allowed after freeze. Rationale for each value: DECISIONS.md.

Values may still be refined *before* the final commit while phases 2-3 are
implemented; every change is recorded in DECISIONS.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Final

POLICY_VERSION: Final[str] = "1.0.0"


@dataclass(frozen=True)
class DataDriftPolicy:
    """Distribution drift of validated bars: PSI per variable, recent vs training reference."""

    statistic: str = "psi"
    features: tuple[str, ...] = ("log_return", "abs_return", "log_volume")
    reference_window: int = 250  # last ~1 trading year of the serving model's training data
    recent_window: int = 30  # last 30 valid sessions
    min_reference_samples: int = 120
    min_recent_samples: int = 20
    bins: int = 5  # quantile bins of the reference; 5 because the recent window is small
    # Flag if ANY variable exceeds this. 0.25 (textbook) fires ~33% on pure noise with
    # n=30; 0.5 gives ~5% false alarms and ~85% detection of a 2x volatility shift.
    psi_threshold: float = 0.5


@dataclass(frozen=True)
class PerformanceDriftPolicy:
    """Bias / performance drift on *matured* labels only (Brier vs causal base rate)."""

    window: int = 20  # most recent matured predictions considered
    min_matured_samples: int = 15
    # Alert when model Brier exceeds base-rate Brier on the same window by this margin.
    brier_margin_vs_baseline: float = 0.03
    # Base rate as in the disclosed scoring baseline: up to 60 labels, clipped.
    baseline_label_window: int = 60
    baseline_clip: tuple[float, float] = (0.05, 0.95)


@dataclass(frozen=True)
class RetrainPolicy:
    # A drift alert is "new actionable" on a 0->1 transition, or if drift persists
    # and at least ``cooldown_events`` events passed since the last retrain request.
    cooldown_events: int = 5
    min_train_samples: int = 250  # labeled, validated rows required to fit
    max_train_samples: int = 1500  # most recent labeled rows used for fitting
    # Blocked attempts (insufficient data) are retried on each later event.
    retry_blocked_every_event: bool = True


@dataclass(frozen=True)
class QualityGate:
    """Candidate must pass ALL checks on a chronological holdout to be promoted."""

    holdout_size: int = 60  # most recent labeled rows, never used to fit the evaluated model
    min_holdout_samples: int = 40
    # Brier(candidate) <= Brier(base-rate baseline) + tolerance
    max_brier_delta_vs_baseline: float = 0.0
    # Brier(candidate) <= Brier(incumbent) + tolerance (same holdout)
    max_brier_delta_vs_incumbent: float = 0.005
    # Every holdout probability must be finite and inside [0, 1].
    require_finite_probabilities: bool = True


@dataclass(frozen=True)
class ServingPolicy:
    min_history_bars: int = 60  # valid bars needed to compute features for the target row
    probability_clip: tuple[float, float] = (0.02, 0.98)
    # Stop retrying a submission this many seconds before the server deadline.
    submit_deadline_margin_seconds: float = 3.0
    model_version_prefix: str = "nvda-v"


DATA_DRIFT: Final = DataDriftPolicy()
PERFORMANCE_DRIFT: Final = PerformanceDriftPolicy()
RETRAIN: Final = RetrainPolicy()
QUALITY_GATE: Final = QualityGate()
SERVING: Final = ServingPolicy()


def policy_snapshot() -> dict[str, Any]:
    """All frozen criteria as a JSON-serializable dict, for evidence ``details``."""
    return {
        "policy_version": POLICY_VERSION,
        "data_drift": asdict(DATA_DRIFT),
        "performance_drift": asdict(PERFORMANCE_DRIFT),
        "retrain": asdict(RETRAIN),
        "quality_gate": asdict(QUALITY_GATE),
        "serving": asdict(SERVING),
    }
