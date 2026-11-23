"""Hourly-horizon PV forecasts on five-minute source slots."""
from dataclasses import dataclass

import numpy as np

SLOTS_PER_DAY = 288
HORIZON = 12


def origins_for_days(start_day, stop_day, stride=1):
    """Issue inside each [start_day, stop_day) with all target slots on that day."""
    slots = np.arange(0, SLOTS_PER_DAY - HORIZON + 1, stride)
    origins = (np.arange(start_day, stop_day)[:, None] * SLOTS_PER_DAY + slots).ravel()
    return origins[origins > 0]


def windows(series, origins):
    return np.lib.stride_tricks.sliding_window_view(series, HORIZON)[origins]


@dataclass
class ResidualModel:
    persistence_weights: np.ndarray
    dark_slots: np.ndarray
    previous_cal: np.ndarray
    da_cal: np.ndarray
    residual_cal: np.ndarray
    n_neighbors: int

    @classmethod
    def fit(cls, actual_train, da_train, previous_at_cal_start, actual_cal, da_cal,
            n_neighbors=30):
        """Inputs are consecutive complete days, expressed per unit of nameplate."""
        series = [np.asarray(x, dtype=float) for x in
                  (actual_train, da_train, actual_cal, da_cal)]
        actual_train, da_train, actual_cal, da_cal = series
        for x in series:
            if (x.ndim != 1 or len(x) == 0 or len(x) % SLOTS_PER_DAY or
                    not np.all(np.isfinite(x) & (x >= 0) & (x <= 1))):
                raise ValueError("Expected complete days in [0,1]")
        if len(actual_train) != len(da_train) or len(actual_cal) != len(da_cal):
            raise ValueError("Actual and day-ahead dates must match")
        days_cal = len(actual_cal) // SLOTS_PER_DAY
        if not 1 <= n_neighbors <= days_cal:
            raise ValueError("Need one or more available calibration days per neighbor")
        if not np.isfinite(previous_at_cal_start) or not 0 <= previous_at_cal_start <= 1:
            raise ValueError("Previous observation must be in [0,1]")
        train_origins = origins_for_days(0, len(actual_train) // SLOTS_PER_DAY)
        da = windows(da_train, train_origins)
        direction = actual_train[train_origins - 1, None] - da
        denominator = np.sum(direction**2, axis=0)
        numerator = np.sum(direction * (windows(actual_train, train_origins) - da), axis=0)
        weights = np.clip(np.divide(numerator, denominator, out=np.zeros_like(numerator),
                                    where=denominator > 0), 0, 1)
        dark = np.max(actual_train.reshape(-1, SLOTS_PER_DAY), axis=0) == 0
        # Keep the last hour of each day inside its original day-ahead issuance.
        offsets = np.arange(SLOTS_PER_DAY - HORIZON + 1)
        indices = np.arange(days_cal)[:, None] * SLOTS_PER_DAY + offsets
        lagged = np.r_[previous_at_cal_start, actual_cal[:-1]][indices]
        day_ahead = windows(da_cal, indices)
        model = cls(weights, dark, lagged, day_ahead, np.empty(0), n_neighbors)
        point = model.point(lagged, day_ahead, offsets)
        model.residual_cal = windows(actual_cal, indices) - point
        return model

    def point(self, previous, day_ahead, slot):
        raw = day_ahead + self.persistence_weights * (np.asarray(previous)[..., None] - day_ahead)
        dark = self.dark_slots[np.asarray(slot)[..., None] + np.arange(HORIZON)]
        return np.where(dark, 0.0, raw)

    def forecast(self, previous, day_ahead, slot, rng, n_samples=200, conditional=True):
        """One forecast from the previous completed 5-min observation and known DA.

        Input/output are per unit. The slot is the first target's within-day index.
        Each row of scenarios represents one jointly sampled one-hour trajectory.
        """
        day_ahead = np.asarray(day_ahead, dtype=float)
        if (not isinstance(slot, (int, np.integer)) or not 0 <= slot <= SLOTS_PER_DAY-HORIZON
                or day_ahead.shape != (HORIZON,) or not np.all(np.isfinite(day_ahead))
                or np.any((day_ahead < 0) | (day_ahead > 1)) or not 0 <= previous <= 1
                or n_samples < 1):
            raise ValueError("Invalid PV origin or input")
        point = self.point(previous, day_ahead, slot)
        candidates = np.arange(len(self.previous_cal))
        if conditional:
            distance = ((self.previous_cal[:, slot] - previous)**2
                        + np.mean((self.da_cal[:, slot] - day_ahead)**2, axis=-1))
            candidates = np.argsort(distance, kind="stable")[:self.n_neighbors]
        selected = rng.choice(candidates, n_samples, replace=True)
        scenarios = np.clip(point + self.residual_cal[selected, slot], 0, 1)
        scenarios[:, self.dark_slots[slot:slot+HORIZON]] = 0
        return point, scenarios
