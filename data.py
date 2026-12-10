from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common import models, read


@dataclass
class InputTransform:
  columns: tuple[int, ...]
  scaler: models.StandardScaler

  def __call__(self, inputs: np.ndarray | torch.Tensor) -> torch.Tensor:
    values = torch.as_tensor(inputs, dtype=torch.float32).clone()
    if self.columns:
      values[:, self.columns] = self.scaler.transform(values[:, self.columns])
    return values


@dataclass
class PreparedSplit:
  raw_inputs: np.ndarray
  raw_targets: np.ndarray
  inputs: torch.Tensor
  targets: torch.Tensor


@dataclass
class PreparedData:
  input_names: tuple[str, ...]
  output_names: tuple[str, ...]
  train: PreparedSplit
  validation: PreparedSplit
  test: PreparedSplit | None
  loaders: dict[str, DataLoader]
  transform_inputs: InputTransform
  target_scaler: models.StandardScaler


def prepare_data(
  training_path: str | PathLike[str],
  validation_path: str | PathLike[str],
  *,
  test_path: str | PathLike[str] | None = None,
  scaled_features: Sequence[str] = (),
  batch_size: int = 256,
) -> PreparedData:
  """Load named regression splits and fit preprocessing on training data only."""
  train_data_dict = read.read_pkl(training_path)
  input_names = tuple(train_data_dict["inputs"])
  output_names = tuple(train_data_dict["outputs"])
  if len(set(input_names)) != len(input_names) or len(set(output_names)) != len(output_names):
    raise ValueError("Training input and output names must be unique within each group.")
  input_col_dict = {name: index for index, name in enumerate(input_names)}
  scaled_cols = tuple(input_col_dict[feature] for feature in scaled_features)
  input_scaler = models.StandardScaler()
  transform_inputs = InputTransform(scaled_cols, input_scaler)

  def prepare_split(split_name: str, split_data_dict: dict) -> PreparedSplit:
    if (
      tuple(split_data_dict["inputs"]) != input_names
      or tuple(split_data_dict["outputs"]) != output_names
    ):
      raise ValueError(
        f"{split_name} split must have the same input and output columns as training."
      )
    X = np.asarray(split_data_dict["X"])
    y = np.asarray(split_data_dict["y"])
    if (
      X.ndim != 2
      or y.ndim != 2
      or len(X) == 0
      or X.shape != (len(y), len(input_names))
      or y.shape[1] != len(output_names)
    ):
      raise ValueError(
        f"{split_name} split must have nonempty X and y with matching rows and columns."
      )
    if split_name == "train" and scaled_cols:
      train_X = torch.as_tensor(X, dtype=torch.float32)
      input_scaler.fit(train_X[:, scaled_cols])
    return PreparedSplit(
      raw_inputs=X,
      raw_targets=y,
      inputs=transform_inputs(X),
      targets=torch.tensor(y, dtype=torch.float32),
    )

  train_split = prepare_split("train", train_data_dict)
  val_split = prepare_split("validation", read.read_pkl(validation_path))
  test_split = None
  if test_path is not None:
    test_split = prepare_split("test", read.read_pkl(test_path))

  # Fit target scaling on the training split and build the loaders.
  target_scaler = models.StandardScaler()
  scaled_train_y = target_scaler.fit_transform(train_split.targets)
  scaled_val_y = target_scaler.transform(val_split.targets)
  train_dataset = TensorDataset(train_split.inputs, scaled_train_y)
  val_dataset = TensorDataset(val_split.inputs, scaled_val_y)
  return PreparedData(
    input_names=input_names,
    output_names=output_names,
    train=train_split,
    validation=val_split,
    test=test_split,
    loaders={
      "train": DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
      "val": DataLoader(val_dataset, batch_size=batch_size),
    },
    transform_inputs=transform_inputs,
    target_scaler=target_scaler,
  )


def random_split_indices(
  n_samples: int,
  seed: int,
  train_frac: float = 0.8,
) -> tuple[list[int], list[int]]:
  train_size = int(train_frac * n_samples)

  generator = torch.Generator().manual_seed(seed)
  indices = torch.randperm(n_samples, generator=generator).tolist()

  train_idx = indices[:train_size]
  val_idx = indices[train_size:]

  return train_idx, val_idx
