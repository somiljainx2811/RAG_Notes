# Module 39 — Production Confidence Calibration: Brier Scoring, Drift Detection & Hysteresis-Controlled Reliability
*(Source: P60, P61, P62 — the course's own `rag_lab/` practicals. Module 32
introduced Cohen's Kappa and calibration curves conceptually; Module 34
described calibration as a formal requirement. Neither built the actual
production system: a calibrator you can query, a statistically rigorous
drift detector, and — the hardest part — a controller that decides when
observed drift is real enough to act on, without flapping between states on
every noisy window. This module builds all three, exactly as the course's
own P60–P64 practicals do.)*

## 1. What calibration actually requires, restated precisely

Module 34 §14 stated the requirement: if a model says `confidence = 0.9`
across many predictions, roughly 90% should actually be correct. This module
builds the three components that make that requirement checkable and
actionable in production: **an evaluator** (is the current confidence output
calibrated, right now?), **a calibrator** (given a raw confidence, what's
the empirically-corrected value?), and **a controller** (has calibration
quality actually degraded enough to act on, or is this just noise?).

## 2. The Brier score — a single number, correctly interpreted

```python
# FILE: src/calibration_evaluator.py
# STATUS: new file (Module 39) — matches rag_lab/'s own
# src/calibration_evaluator.py

from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class CalibrationObservation:
    predicted_confidence: float   # what the system claimed, in [0, 1]
    outcome: int                  # 1 if the prediction was correct, 0 otherwise

    def __post_init__(self):
        if not 0.0 <= self.predicted_confidence <= 1.0:
            raise ValueError("predicted_confidence must be between 0.0 and 1.0")
        if self.outcome not in (0, 1):
            raise ValueError("outcome must be 0 or 1")


class CalibrationEvaluator:
    """Computes calibration metrics. Brier score alone is a proper scoring
    rule — lower is strictly better, and unlike accuracy it penalizes
    confident WRONG predictions much more than uncertain ones."""

    @staticmethod
    def brier_score(observations: Iterable[CalibrationObservation]) -> float:
        values = list(observations)
        if not values:
            raise ValueError("At least one observation is required")
        total = sum((item.predicted_confidence - item.outcome) ** 2 for item in values)
        return total / len(values)
```
**Why squared error, and why this matters practically**: a model that says
`confidence = 0.95` and is wrong contributes `(0.95 − 0)² = 0.9025` to the
Brier score — a large penalty. A model that says `confidence = 0.55` and is
wrong contributes only `(0.55 − 0)² = 0.3025`. **Confident wrong answers are
punished far more than uncertain wrong answers** — exactly the incentive
structure Module 34 §17 argues abstention needs: a system that hedges
honestly when uncertain scores better than one that's uniformly
overconfident, even if both get the same fraction of answers right overall.

## 3. Reliability bins and Expected Calibration Error

Brier score is one number; it doesn't tell you *where* in the confidence
range calibration breaks down. **Reliability bins** do:

```python
# FILE: src/calibration_evaluator.py (continued)

@dataclass
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    empirical_accuracy: float

    @property
    def calibration_gap(self) -> float:
        return abs(self.mean_confidence - self.empirical_accuracy)


class CalibrationEvaluator:  # continued
    @staticmethod
    def reliability_bins(observations, num_bins: int = 10) -> List["ReliabilityBin"]:
        if num_bins <= 0:
            raise ValueError("num_bins must be positive")

        bins: List[list] = [[] for _ in range(num_bins)]
        for observation in observations:
            index = int(observation.predicted_confidence * num_bins)
            index = min(index, num_bins - 1)   # confidence == 1.0 lands in the last bin, not out of range
            bins[index].append(observation)

        result = []
        for index, items in enumerate(bins):
            if not items:
                continue   # empty bins are skipped, not reported as zero-gap
            lower, upper = index / num_bins, (index + 1) / num_bins
            mean_confidence = sum(i.predicted_confidence for i in items) / len(items)
            empirical_accuracy = sum(i.outcome for i in items) / len(items)
            result.append(ReliabilityBin(lower, upper, len(items), mean_confidence, empirical_accuracy))
        return result

    @classmethod
    def expected_calibration_error(cls, observations, num_bins: int = 10) -> float:
        values = list(observations)
        if not values:
            raise ValueError("At least one observation is required")
        bins = cls.reliability_bins(values, num_bins)
        total = len(values)
        # ECE is a SAMPLE-WEIGHTED average of per-bin gaps -- a bin with 5
        # observations contributes far less to the final number than one
        # with 500, even if their individual gaps are identical.
        return sum((b.count / total) * b.calibration_gap for b in bins)
```
**Why the weighting matters**: a bin with 3 observations and a huge gap
shouldn't dominate the overall ECE the way a bin with 3,000 observations and
a moderate gap should — sample-weighting is what keeps ECE from being
dominated by statistical noise in sparsely-populated confidence ranges.

## 4. Empirical calibration — correcting confidence, not just measuring it

Once miscalibration is detected, the fix is **empirical recalibration**: map
each raw confidence to the *actually observed* accuracy of predictions that
fell in the same bin historically.

```python
# FILE: src/calibration_evaluator.py (continued)

class EmpiricalCalibrator:
    """Confidence values are mapped to the OBSERVED accuracy of their
    reliability bin, rather than trusted at face value. This directly
    replaces Module 34's warning that 'LLM-stated confidence is frequently
    poorly calibrated' with a concrete correction mechanism."""

    def __init__(self, observations: Sequence[CalibrationObservation], num_bins: int = 10):
        if not observations:
            raise ValueError("At least one observation is required")
        self.observations = list(observations)
        self.num_bins = num_bins
        self.bins = CalibrationEvaluator.reliability_bins(self.observations, num_bins)

    def calibrate(self, confidence: float) -> float:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        index = min(int(confidence * self.num_bins), self.num_bins - 1)
        for bin_item in self.bins:
            bin_index = int(bin_item.lower * self.num_bins)
            if bin_index == index:
                return bin_item.empirical_accuracy
        return confidence   # no historical data for this range: fall back to raw value, don't invent one
```
**The fallback matters**: if a bin has no historical observations at all,
`calibrate()` returns the raw confidence rather than guessing a corrected
value from nothing — an honest "we have no correction to apply here" rather
than a fabricated one.

```python
# FILE: src/test_calibration_evaluator.py
# STATUS: new file (Module 39) — mirrors the course's own test suite

from calibration_evaluator import CalibrationObservation, CalibrationEvaluator, EmpiricalCalibrator


def main():
    # Overconfident model: always says 0.95, but only right 60% of the time
    observations = (
        [CalibrationObservation(0.95, 1) for _ in range(60)]
        + [CalibrationObservation(0.95, 0) for _ in range(40)]
    )

    brier = CalibrationEvaluator.brier_score(observations)
    assert brier > 0.15   # a meaningfully bad score, not near-zero

    ece = CalibrationEvaluator.expected_calibration_error(observations, num_bins=10)
    assert ece > 0.3   # the gap between stated 0.95 and actual 0.60 should show up clearly

    calibrator = EmpiricalCalibrator(observations, num_bins=10)
    corrected = calibrator.calibrate(0.95)
    assert abs(corrected - 0.60) < 0.01   # corrected value should track the OBSERVED accuracy, not the stated confidence

    print(f"Brier: {brier:.3f}, ECE: {ece:.3f}, corrected 0.95 -> {corrected:.3f}")
    print("Calibration evaluator test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_calibration_evaluator.py
```

## 5. Decision thresholds built on calibrated, not raw, confidence

```python
# FILE: src/evidence_decision_policy.py
# STATUS: new file (Module 39)

from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionThreshold:
    accept_at: float
    reject_below: float

    def __post_init__(self):
        if not 0.0 <= self.reject_below <= self.accept_at <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= reject_below <= accept_at <= 1")


class EvidenceDecisionPolicy:
    """Directly extends risk_aware_threshold.py (Module 34 sec 11) with a
    THREE-way outcome instead of two: a calibrated confidence in the gap
    between reject_below and accept_at is neither clearly good nor clearly
    bad -- it's UNCERTAIN, and should route to retrieval/escalation rather
    than being forced into accept or reject."""

    def __init__(self, threshold: DecisionThreshold, calibrator):
        self.threshold = threshold
        self.calibrator = calibrator   # an EmpiricalCalibrator instance

    def decide(self, raw_confidence: float) -> str:
        calibrated = self.calibrator.calibrate(raw_confidence)
        if calibrated >= self.threshold.accept_at:
            return "ACCEPT"
        if calibrated < self.threshold.reject_below:
            return "REJECT"
        return "UNCERTAIN"
```
This is the concrete implementation of Module 34 §11's `RiskAwareThresholdEngine`
— but critically, deciding against a **calibrated** confidence rather than
the raw, potentially overconfident value a model self-reports. Skipping
calibration and thresholding raw confidence directly is exactly the failure
mode this whole module exists to prevent.

## 6. Calibration is not static — the temporal calibration window

A calibrator built once at launch goes stale: the query distribution
shifts, the underlying model gets upgraded, the corpus changes (Module 22's
knowledge drift, now specifically affecting confidence calibration rather
than factual content). **Calibration must be measured continuously, in
sliding windows over time**, not computed once and trusted forever.

```python
# FILE: src/temporal_calibration_window.py
# STATUS: new file (Module 39) — matches rag_lab/'s own
# src/temporal_calibration_window.py

from collections import deque


class TemporalCalibrationWindow:
    """A bounded, time-scoped buffer of recent calibration observations.
    Two windows (an older 'reference' window and a newer 'current' one) are
    what TemporalDriftDetector (section 7) compares to detect whether
    calibration has actually shifted."""

    def __init__(self, max_size: int = 500, bin_count: int = 10):
        self.max_size = max_size
        self.bin_count = bin_count
        self._observations = deque(maxlen=max_size)

    def add_observation(self, confidence: float, outcome: int, timestamp) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        if outcome not in (0, 1):
            raise ValueError("outcome must be 0 or 1")
        self._observations.append((confidence, outcome, timestamp))

    @property
    def sample_count(self) -> int:
        return len(self._observations)

    def brier_score(self) -> float | None:
        if not self._observations:
            return None
        from calibration_evaluator import CalibrationObservation, CalibrationEvaluator
        obs = [CalibrationObservation(c, o) for c, o, _ in self._observations]
        return CalibrationEvaluator.brier_score(obs)

    def expected_calibration_error(self) -> float | None:
        if not self._observations:
            return None
        from calibration_evaluator import CalibrationObservation, CalibrationEvaluator
        obs = [CalibrationObservation(c, o) for c, o, _ in self._observations]
        return CalibrationEvaluator.expected_calibration_error(obs, self.bin_count)
```

## 7. Detecting drift with Jensen-Shannon divergence — not just "the score got worse"

A naive drift check compares `current_ECE > reference_ECE` — but ECE alone
conflates two genuinely different phenomena: the model's confidence
*distribution* could shift (it now says 0.6 more often than 0.9, regardless
of accuracy) or its *accuracy given confidence* could shift (it still says
0.9 as often, but is now wrong more of the time). **Both matter, and they
need separate detection.**

```python
# FILE: src/temporal_drift_detector.py
# STATUS: new file (Module 39) — matches rag_lab/'s own
# src/temporal_drift_detector.py

import math


class TemporalDriftDetector:
    """Detects TWO independent kinds of drift: distribution shift (has the
    shape of the confidence distribution itself changed?) via
    Jensen-Shannon divergence, and calibration drift (has accuracy-given-
    confidence changed?) via the ECE delta between two windows."""

    def __init__(self, minimum_samples: int = 30):
        self.minimum_samples = minimum_samples

    def _histogram(self, confidences, bin_count):
        counts = [0] * bin_count
        for c in confidences:
            index = min(int(c * bin_count), bin_count - 1)
            counts[index] += 1
        total = len(confidences)
        return [0.0] * bin_count if total == 0 else [count / total for count in counts]

    @staticmethod
    def _kl_divergence(p, q):
        epsilon = 1e-12   # avoids log(0) / division by zero for empty bins
        return sum(
            max(pv, epsilon) * math.log(max(pv, epsilon) / max(qv, epsilon))
            for pv, qv in zip(p, q)
        )

    def jensen_shannon_divergence(self, reference_window, current_window) -> float | None:
        """JS divergence is SYMMETRIC and BOUNDED (unlike raw KL divergence,
        which is neither) -- making it the right choice for a production
        drift signal that needs a stable, comparable scale over time."""
        if (reference_window.sample_count < self.minimum_samples
                or current_window.sample_count < self.minimum_samples):
            return None   # not enough data to trust a drift signal yet -- explicitly "unknown," not zero

        bin_count = min(reference_window.bin_count, current_window.bin_count)
        ref_confidences = [c for c, _, _ in reference_window._observations]
        cur_confidences = [c for c, _, _ in current_window._observations]
        reference = self._histogram(ref_confidences, bin_count)
        current = self._histogram(cur_confidences, bin_count)
        midpoint = [(r + c) / 2.0 for r, c in zip(reference, current)]
        return (self._kl_divergence(reference, midpoint) + self._kl_divergence(current, midpoint)) / 2.0

    def calibration_drift(self, reference_window, current_window) -> float | None:
        if (reference_window.sample_count < self.minimum_samples
                or current_window.sample_count < self.minimum_samples):
            return None
        reference_ece = reference_window.expected_calibration_error()
        current_ece = current_window.expected_calibration_error()
        if reference_ece is None or current_ece is None:
            return None
        return current_ece - reference_ece   # positive = calibration got WORSE
```
**Why `minimum_samples` gates the calculation entirely, returning `None`
rather than a number**: a JS divergence or ECE delta computed on 3
observations is statistical noise dressed up as a signal — the detector
explicitly refuses to produce a drift verdict until both windows have enough
data to make one meaningful, directly the same "abstain rather than guess"
discipline Module 34 §17 applies to answer confidence, now applied to the
*meta*-question of whether drift itself is real.

```python
# FILE: src/test_temporal_drift_detector.py
# STATUS: new file (Module 39)

from temporal_calibration_window import TemporalCalibrationWindow
from temporal_drift_detector import TemporalDriftDetector


def main():
    detector = TemporalDriftDetector(minimum_samples=30)

    reference = TemporalCalibrationWindow(max_size=200)
    current = TemporalCalibrationWindow(max_size=200)

    # Reference window: well-calibrated confidence around 0.7, correct ~70% of the time
    for i in range(50):
        reference.add_observation(0.7, 1 if i % 10 < 7 else 0, timestamp=i)

    # Current window: same STATED confidence, but accuracy has degraded to ~40%
    for i in range(50):
        current.add_observation(0.7, 1 if i % 10 < 4 else 0, timestamp=100 + i)

    drift = detector.calibration_drift(reference, current)
    assert drift is not None
    assert drift > 0   # ECE should have gotten worse

    # Too few samples: detector must return None, not a misleadingly precise number
    sparse = TemporalCalibrationWindow(max_size=10)
    sparse.add_observation(0.7, 1, timestamp=0)
    assert detector.calibration_drift(reference, sparse) is None

    print(f"Detected calibration drift: {drift:.4f}")
    print("Temporal drift detector test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_temporal_drift_detector.py
```

## 8. Why raw drift detection isn't enough — the flapping problem

Suppose calibration is checked every hour and a source's reliability is
adjusted by however much drift was detected in that hour. **This flaps
constantly** — a single noisy window with slightly elevated drift triggers
a reliability penalty; the next window looks normal and the penalty
reverses; the one after that drifts again. A source's trust score
oscillating hour to hour is worse than useless — it's actively destabilizing
to anything downstream that relies on it (Module 21's `TrustRegistry`,
Module 24's authority hierarchy, Module 29's security scoring all consume
this value).

## 9. Hysteresis — the fix, with asymmetric enter/exit thresholds

**Hysteresis** solves flapping by using *different* thresholds to enter and
exit a state — a well-known control-systems technique, applied here to
reliability management:

```python
# FILE: src/reliability_controller.py
# STATUS: new file (Module 39) — matches rag_lab/'s own
# src/reliability_controller.py

class ReliabilityController:
    """Asymmetric enter/exit thresholds PLUS a required-consecutive-windows
    rule are what prevent a single noisy measurement from swinging
    reliability up or down. This is a materially more sophisticated
    mechanism than the flat threshold Module 21's TrustRegistry uses --
    appropriate specifically because THIS controller updates continuously
    from live, noisy production signal, not a one-time configured tier."""

    DRIFTING = "DRIFTING"
    STABLE = "STABLE"
    RECOVERING = "RECOVERING"

    def __init__(self, state, drift_enter_threshold=0.12, drift_exit_threshold=0.07,
                 decay_rate=0.05, recovery_rate=0.02, maximum_penalty=0.50,
                 required_drift_windows=2, required_stable_windows=3):
        if drift_enter_threshold < drift_exit_threshold:
            raise ValueError("drift_enter_threshold must be greater than drift_exit_threshold.")
        # (additional range validation omitted for brevity — see full source)
        self.state = state
        self.drift_enter_threshold = drift_enter_threshold
        self.drift_exit_threshold = drift_exit_threshold
        self.decay_rate = decay_rate
        self.recovery_rate = recovery_rate
        self.maximum_penalty = maximum_penalty
        self.required_drift_windows = required_drift_windows
        self.required_stable_windows = required_stable_windows

    def _combined_drift(self, calibration_drift, distribution_shift) -> float:
        # Both drift signals from section 7 combined into one control input —
        # equally weighted here; a production system might weight them
        # differently depending on which failure mode matters more.
        calibration_drift = max(0.0, calibration_drift or 0.0)
        distribution_shift = max(0.0, distribution_shift or 0.0)
        return min(1.0, 0.5 * calibration_drift + 0.5 * distribution_shift)

    def update(self, calibration_drift, distribution_shift, sample_count) -> dict:
        if sample_count <= 0:
            return self.state.snapshot()

        combined = self._combined_drift(calibration_drift, distribution_shift)

        # Enter DRIFTING only above the HIGH threshold; return to STABLE only
        # below the LOW threshold. The gap between them (0.07 to 0.12 here)
        # is exactly the hysteresis band that absorbs single-window noise.
        if combined >= self.drift_enter_threshold:
            self.state.mark_drift()
        elif combined <= self.drift_exit_threshold:
            self.state.mark_stable()
        else:
            return {**self.state.snapshot(), "combined_drift": combined, "action": "HOLD"}

        if (self.state.status == self.DRIFTING
                and self.state.consecutive_drift_windows >= self.required_drift_windows):
            penalty = min(self.maximum_penalty, self.decay_rate * combined / self.drift_enter_threshold)
            self.state.set_reliability(self.state.reliability * (1.0 - penalty))
            return {**self.state.snapshot(), "combined_drift": combined, "action": "DECAY"}

        if (self.state.status == self.RECOVERING
                and self.state.consecutive_stable_windows >= self.required_stable_windows):
            recovery = self.recovery_rate * (1.0 - self.state.reliability)
            self.state.set_reliability(self.state.reliability + recovery)
            return {**self.state.snapshot(), "combined_drift": combined, "action": "RECOVER"}

        return {**self.state.snapshot(), "combined_drift": combined, "action": "HOLD"}
```
**A subtle but critical distinction the source material calls out
explicitly**: *detecting* drift and *decaying* reliability are not the same
event. A single window crossing `drift_enter_threshold` moves state to
`DRIFTING` but produces action `HOLD` — only once `required_drift_windows`
*consecutive* drifting windows accumulate does the controller actually
apply a `DECAY` penalty. **This persistence requirement is what makes the
controller resistant to one bad window while still responsive to genuinely
sustained drift** — recovery works the same way in reverse, requiring
`required_stable_windows` consecutive stable windows before reliability
starts climbing back up, so a single lucky good window doesn't immediately
erase an earned penalty either.

```python
# FILE: src/test_reliability_controller.py
# STATUS: new file (Module 39)

from reliability_controller import ReliabilityController


class MockState:
    def __init__(self, reliability=0.9):
        self.reliability = reliability
        self.status = ReliabilityController.STABLE
        self.consecutive_drift_windows = 0
        self.consecutive_stable_windows = 0

    def mark_drift(self):
        self.status = ReliabilityController.DRIFTING
        self.consecutive_drift_windows += 1
        self.consecutive_stable_windows = 0

    def mark_stable(self):
        self.status = ReliabilityController.STABLE
        self.consecutive_stable_windows += 1
        self.consecutive_drift_windows = 0

    def set_reliability(self, value):
        self.reliability = max(0.0, min(1.0, value))

    def snapshot(self):
        return {"reliability": self.reliability, "status": self.status}


def main():
    controller = ReliabilityController(MockState(), required_drift_windows=2)

    # First drifting window: state moves to DRIFTING, but action is HOLD --
    # a single window is never enough to trigger an actual penalty.
    result = controller.update(calibration_drift=0.20, distribution_shift=0.10, sample_count=50)
    assert result["action"] == "HOLD"
    assert result["status"] == "DRIFTING"

    # Second consecutive drifting window: NOW the penalty applies.
    result = controller.update(calibration_drift=0.20, distribution_shift=0.10, sample_count=50)
    assert result["action"] == "DECAY"
    assert result["reliability"] < 0.9

    print(f"Reliability after sustained drift: {result['reliability']:.3f}")
    print("Reliability controller test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_reliability_controller.py
```

## 10. Persistent reliability memory — calibration as a durable record

None of this is useful if it resets on every process restart. The full
production system persists: `TemporalCalibrationWindow` samples, drift
detection events, and reliability state transitions to durable storage — a
**calibration database**, structurally the same discipline Module 24 §13
applies to audit logs, now applied specifically to calibration history. This
is what lets an operator answer *"when did this source's reliability start
degrading, and how long did it take to recover?"* months later, rather than
only observing the current reliability value with no explanation of how it
got there.

## 11. Connecting calibration back to the rest of the course

`ReliabilityController`'s output directly feeds Module 21's
`TrustRegistry.SourceProfile.reliability` — instead of the simple running
ratio Module 21 §4 used (`correct_claim_count / verified_claim_count`), a
production system should drive that field from this module's hysteresis
controller, giving it drift-resistance the simple ratio never had.
`EvidenceDecisionPolicy`'s three-way accept/reject/uncertain output feeds
directly into Module 34 §13's confidence loop — an `UNCERTAIN` verdict is
precisely the signal that should trigger the loop's "retrieve more evidence"
branch rather than either accepting a shaky answer or rejecting outright.
And the whole calibration pipeline is exactly what Module 32 §10's
deployment gate should measure *continuously in production*, not just at
release time — a candidate that passed the pre-deployment gate can still
drift into miscalibration weeks later, which is exactly what this module's
ongoing monitoring, not a one-time check, is built to catch.

## 12. What this module adds, precisely

Nothing in Modules 1–38 is replaced. Module 21's `TrustRegistry` and Module
34's calibration principles both assumed a working calibration measurement
and correction system existed underneath them — this module builds it: a
proper scoring rule (Brier score) and sample-weighted ECE for measuring
calibration correctly, empirical recalibration for correcting it, dual drift
detection (distribution shift via Jensen-Shannon divergence, calibration
drift via ECE delta) for knowing when it's degrading, and — the piece most
systems skip — a hysteresis controller with asymmetric thresholds and
persistence requirements that keeps reliability scores stable under noisy
production signal instead of flapping on every measurement.
