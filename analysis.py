import numpy as np


# Per-observation errors
def residuals(true, pred):
  """Return signed errors (prediction minus target)."""
  true, pred = _paired_arrays(true, pred)
  return pred - true


def absolute_error(true, pred):
  """Return the absolute error for each observation in the original units."""
  return np.abs(residuals(true, pred))


def absolute_relative_error(true, pred):
  """Return each absolute error as a fraction of its absolute target, or NaN at zero."""
  true, pred = _paired_arrays(true, pred)
  return _divide_or_nan(np.abs(pred - true), np.abs(true))


def relative_normalized_error(true, pred, axis=None):
  """Scale each absolute error by the mean absolute target, or return NaN at zero."""
  true, pred = _paired_arrays(true, pred, dtype=None)
  mean_abs_true = np.mean(np.abs(true), axis=axis, keepdims=axis is not None)
  return _divide_or_nan(np.abs(true - pred), mean_abs_true)


# Error metrics
def mae(true, pred, axis=None):
  """Return the mean absolute error in the original units."""
  return np.mean(absolute_error(true, pred), axis=axis)


def rmse(true, pred, axis=None):
  """Return the root mean squared error in the original units."""
  true, pred = _paired_arrays(true, pred, dtype=None)
  return np.sqrt(np.mean((true - pred) ** 2, axis=axis))


def mean_bias(true, pred, axis=None):
  """Return the mean signed error; positive values indicate overprediction."""
  return np.mean(residuals(true, pred), axis=axis)


def normalized_error(true, pred, *, metric, scale, axis=None):
  """Divide a reduced error by a target scale, returning NaN for zero scales.

  ``metric(true, pred, axis=axis)`` and ``scale(true, axis=axis)`` must reduce
  over the same axis without keeping the reduced dimensions. The result is
  unitless when the error and scale have the same units.
  """
  true, pred = _paired_arrays(true, pred, dtype=None)
  error = metric(true, pred, axis=axis)
  target_scale = scale(true, axis=axis)
  return _divide_or_nan(error, target_scale)


def error_quantiles(true, pred, q, axis=None):
  """Return quantiles of absolute error, with q in [0, 1]."""
  return np.quantile(absolute_error(true, pred), q, axis=axis)


# Fit and similarity
def r2_score(true, pred, axis=None):
  """Return the coefficient of determination, or NaN for constant targets."""
  true, pred = _paired_arrays(true, pred)
  squared_error = np.sum((pred - true) ** 2, axis=axis)
  centered_true = true - true.mean(axis=axis, keepdims=True)
  total_variation = np.sum(centered_true**2, axis=axis)
  total_variation = np.where(np.ptp(true, axis=axis) == 0, 0, total_variation)
  return 1 - _divide_or_nan(squared_error, total_variation)


def pearson_r(true, pred, axis=None):
  """Return Pearson correlation, or NaN if either input is constant."""
  true, pred = _paired_arrays(true, pred)
  centered_true = true - true.mean(axis=axis, keepdims=True)
  centered_pred = pred - pred.mean(axis=axis, keepdims=True)
  constant_input = (np.ptp(true, axis=axis) == 0) | (np.ptp(pred, axis=axis) == 0)
  correlation = _cosine_similarity(centered_true, centered_pred, axis)
  return np.where(constant_input, np.nan, correlation)[()]


def cosine_similarity(a, b, axis=-1):
  """Compare vector directions, returning NaN if either vector has zero norm."""
  a, b = _paired_arrays(a, b)
  return _cosine_similarity(a, b, axis)


# Descriptive statistics
def mean_absolute(values, axis=None):
  """Return the mean absolute value along the requested axis."""
  values = _as_metric_array(values)
  return np.mean(np.abs(values), axis=axis)


def summarize(values, axis=None):
  """Summarize an array using population standard deviation."""
  values = np.asarray(values)
  return {
    "count": np.broadcast_to(1, values.shape).sum(axis=axis),
    "mean": values.mean(axis=axis),
    "std": values.std(axis=axis),
    "median": np.median(values, axis=axis),
    "min": values.min(axis=axis),
    "max": values.max(axis=axis),
  }


# Model explainability
def get_shap_values(model, background, explain):
  import shap

  explainer = shap.DeepExplainer(model, background)
  shap_vals = explainer.shap_values(explain)
  return np.asarray(shap_vals)


# Internal helpers
def _as_metric_array(values, dtype=None):
  values = np.asarray(values, dtype=dtype)
  # Promote integers before taking magnitudes, subtracting, or squaring.
  if values.dtype.kind in "biu":
    values = values.astype(float)
  return values


def _paired_arrays(first, second, *, dtype=float):
  first = _as_metric_array(first, dtype=dtype)
  second = _as_metric_array(second, dtype=dtype)
  if first.shape != second.shape:
    raise ValueError(f"Expected matching shapes, got {first.shape} and {second.shape}.")
  return first, second


def _divide_or_nan(numerator, denominator):
  denominator = np.asarray(denominator)
  shape = np.broadcast(numerator, denominator).shape
  dtype = np.result_type(numerator, denominator)
  if dtype.kind in "biu":
    dtype = float
  result = np.full(shape, np.nan, dtype=dtype)
  np.divide(numerator, denominator, out=result, where=denominator != 0)
  return result[()]


def _cosine_similarity(a, b, axis):
  dot_product = np.sum(a * b, axis=axis)
  norm_a = np.sqrt(np.sum(a**2, axis=axis))
  norm_b = np.sqrt(np.sum(b**2, axis=axis))
  return _divide_or_nan(dot_product, norm_a * norm_b)
