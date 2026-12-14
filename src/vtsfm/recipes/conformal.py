# Adapted from sktime 1.2.0's conformal calibration loop.
# Source: sktime/forecasting/conformal.py (authors fkiraly and bethrice44).
# BSD 3-Clause License
#
# Copyright (c) 2019 - present, The sktime developers.
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#


"""Limit the work per calibration origin in sktime 1.2.0.

sktime still computes the intervals and the final forecast. It keeps
the same coverage, quantiles and sign convention for residuals.

The fit at each origin uses ``y.iloc[:origin]``. Column ``origin`` therefore
holds lead 1. For step ``k``, sktime reads diagonal ``k`` of the residual
matrix. This gives lead ``k + 1``. Steps 1 through H need leads 2 through H + 1.
"""

from numbers import Integral

import numpy as np
import pandas as pd
from sktime.datatypes import convert_to
from sktime.forecasting.conformal import ConformalIntervals


class BatchedConformalIntervals(ConformalIntervals):
    """Batch point forecasts during initial calibration.

    ``batch_predict(forecasters, future_indexes)`` receives independent fitted
    clones and their original future indexes. Return one Series per clone
    with the exact target index. The callback groups compatible contexts
    and horizons. ``batch_size`` limits the clones per callback.

    If ``cap_calibration_horizon=True``, forecast at most ``max(fh) + 1``
    steps per origin. Later residuals stay NaN. The cap needs a known
    positive horizon. A capped fit rejects longer intervals and parameter
    updates. Refit in either case. Without a callback, the capped path
    fits, scores and releases one origin at a time.

    The original sktime calculation handles covariates, sampled origins,
    explicit ``n_jobs``, uncapped updates and multi-index series. It also
    applies when both the callback and cap are absent.
    """

    def __init__(self, forecaster, method='empirical', initial_window=None,
                 sample_frac=None, verbose=False, n_jobs=None, *,
                 batch_predict=None, batch_size=64, cap_calibration_horizon=False):
        if batch_predict is not None and not callable(batch_predict):
            raise TypeError('batch_predict must be callable')
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or not 1 <= batch_size <= 256:
            raise ValueError('batch_size must be an integer in [1,256]')
        if not isinstance(cap_calibration_horizon, bool):
            raise TypeError('cap_calibration_horizon must be a bool')
        self.batch_predict = batch_predict
        self.batch_size = batch_size
        self.cap_calibration_horizon = cap_calibration_horizon
        super().__init__(forecaster=forecaster, method=method,
                         initial_window=initial_window, sample_frac=sample_frac,
                         verbose=verbose, n_jobs=n_jobs)

    def _needed_lead(self, fh):
        """Return the last residual lead that sktime reads for this horizon."""
        steps = np.asarray(fh.to_relative(self.cutoff))
        return int(steps.max()) + 1 if len(steps) and steps.max() >= 1 else None

    def _compute_sliding_residuals(self, y, X, forecaster, initial_window,
                                   sample_frac, update=False):
        # Both the fit-time and predict-time residual paths set self._fh first.
        horizon = (self._needed_lead(self._fh)
                   if self.cap_calibration_horizon and self._fh is not None else None)
        batch_predict = self.batch_predict
        supports = getattr(batch_predict, 'supports_forecaster', None)
        if supports is not None and not supports(forecaster):
            batch_predict = None
        self.calibration_horizon_ = None
        if ((batch_predict is None and horizon is None) or X is not None or update
                or sample_frac is not None or self.n_jobs is not None or isinstance(y.index, pd.MultiIndex)):
            return super()._compute_sliding_residuals(
                y, X, forecaster, initial_window, sample_frac, update)
        self.calibration_horizon_ = horizon
        y = convert_to(y, 'pd.Series')
        first = self._parse_initial_window(y, initial_window)
        index = y.iloc[first:].index
        residuals = pd.DataFrame(index=index, columns=index, dtype=float)

        if batch_predict is None:
            # Keep sktime's random draw order and only one extra copy of the weights.
            for origin in range(first, len(y)):
                target = y.iloc[origin:origin + horizon]
                fitted = forecaster.clone().fit(y.iloc[:origin], fh=target.index)
                residuals.loc[y.index[origin]] = fitted.predict_residuals(target)
                del fitted  # Release the model before the next fit.
            return residuals

        for start in range(first, len(y), self.batch_size):
            origins = range(start, min(start + self.batch_size, len(y)))
            clones, targets = [], []
            for origin in origins:
                target = y.iloc[origin:] if horizon is None else y.iloc[origin:origin + horizon]
                fitted = forecaster.clone().fit(y.iloc[:origin], fh=target.index)
                clones.append(fitted)
                targets.append(target)
            result = batch_predict(tuple(clones), tuple(target.index for target in targets))
            try:
                iterator = iter(result)
            except TypeError:
                predictions = ()
            else:
                predictions = tuple(iterator)
            if len(predictions) != len(clones):
                predictions = (None,) * len(clones)
            for origin, fitted, target, prediction in zip(origins, clones, targets, predictions):
                values = None
                if isinstance(prediction, pd.Series) and prediction.index.equals(target.index):
                    try:
                        values = prediction.to_numpy(dtype=float)
                    except (TypeError, ValueError):
                        pass
                if values is None or not np.isfinite(values).all():
                    residuals.loc[y.index[origin]] = fitted.predict_residuals(target)
                else:
                    if (pd.api.types.is_integer_dtype(target.dtype)
                            and pd.api.types.is_integer_dtype(prediction.dtype)):
                        # Subtract Python integers before rounding or fixed-width overflow.
                        difference = target.astype(object) - prediction.astype(object)
                        difference = difference.to_numpy(dtype=float, na_value=np.nan)
                    else:
                        difference = target.to_numpy(dtype=float) - values
                    residuals.loc[y.index[origin], target.index] = difference
                # Only uncapped updates need these models. Retaining them can
                # keep one GPU copy of Moirai per origin.
                if horizon is None:
                    self.forecasters_.append({'id': str(y.index[origin]), 'forecaster': fitted})
        return residuals

    def _update(self, y, X=None, update_params=True):
        # An update would mix capped and uncapped residuals.
        if update_params and getattr(self, 'calibration_horizon_', None) is not None:
            raise NotImplementedError('update after capped calibration is unsupported; refit instead')
        return super()._update(y, X, update_params=update_params)

    def _predict_interval_series(self, fh, coverage, y_pred):
        horizon = getattr(self, 'calibration_horizon_', None)
        if self.fh_early_ and horizon is not None:
            needed = self._needed_lead(fh)
            if needed is not None and needed > horizon:
                raise ValueError(f'Interval needs residual lead {needed}, but calibration was '
                                 f'capped at {horizon}; refit with this horizon')
        return super()._predict_interval_series(fh, coverage, y_pred)
