from collections.abc import Mapping

from optuna.distributions import CategoricalDistribution as Categorical
from optuna.distributions import FloatDistribution as Float
from optuna.distributions import IntDistribution as Int
from optuna.trial import BaseTrial

ParameterValue = str | bool | int | float | None
SearchSpace = Mapping[str, Categorical | Float | Int]

_DISTRIBUTIONS = {"categorical": Categorical, "float": Float, "int": Int}


def parse_search_space(config: Mapping) -> dict[str, Categorical | Float | Int]:
  """Build Optuna distributions from an ordered mapping of type and constructor options."""
  if not isinstance(config, Mapping):
    raise ValueError("Expected tuning.search_space to be a mapping.")

  search_space = {}
  for param_name, distribution_dict in config.items():
    if not isinstance(param_name, str) or not param_name:
      raise ValueError(f"Expected a nonempty search parameter name, got {param_name!r}.")
    if not isinstance(distribution_dict, Mapping):
      raise ValueError(f"Expected a distribution mapping for {param_name!r}.")

    distribution_kwargs = dict(distribution_dict)
    distribution_type = distribution_kwargs.pop("type", None)
    if not isinstance(distribution_type, str) or distribution_type not in _DISTRIBUTIONS:
      raise ValueError(f"Unsupported distribution type for {param_name!r}: {distribution_type!r}.")

    if distribution_type == "categorical":
      choices = distribution_kwargs.get("choices")
      if not isinstance(choices, (list, tuple)) or not all(
        isinstance(choice, (str, bool, int, float)) or choice is None for choice in choices
      ):
        raise ValueError(f"{param_name!r}: choices must be a sequence of scalar values.")
    else:
      if type(distribution_kwargs.get("log", False)) is not bool:
        raise ValueError(f"{param_name!r}: log must be a boolean.")
      is_int = distribution_type == "int"
      number_types = (int,) if is_int else (int, float)
      for field in ("low", "high", "step"):
        if field not in distribution_kwargs:
          continue
        value = distribution_kwargs[field]
        if not is_int and field == "step" and value is None:
          continue
        if type(value) not in number_types:
          expected = "an integer" if is_int else "a number"
          raise ValueError(f"{param_name!r}: {field} must be {expected}.")
    search_space[param_name] = _DISTRIBUTIONS[distribution_type](**distribution_kwargs)
  return search_space


def suggest_params(
  trial: BaseTrial,
  search_space: SearchSpace,
) -> dict[str, ParameterValue]:
  """Sample an ordered mapping of Optuna distributions."""
  params = {}
  for name, distribution in search_space.items():
    if isinstance(distribution, Categorical):
      params[name] = trial.suggest_categorical(name, distribution.choices)
    elif isinstance(distribution, Float):
      params[name] = trial.suggest_float(
        name, distribution.low, distribution.high, step=distribution.step, log=distribution.log
      )
    elif isinstance(distribution, Int):
      params[name] = trial.suggest_int(
        name, distribution.low, distribution.high, step=distribution.step, log=distribution.log
      )
    else:
      raise TypeError(f"Unsupported distribution for {name!r}: {type(distribution).__name__}")
  return params
