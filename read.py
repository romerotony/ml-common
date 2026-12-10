import argparse
import os
import pickle
from collections.abc import Sequence

import yaml


def parse_cli(argv: Sequence[str] | None = None) -> dict:
  """Parse the shared experiment flags, defaulting to the command line."""
  parser = argparse.ArgumentParser()

  parser.add_argument(
    "-c", "--config", dest="config_path", required=True, help="Path to config file"
  )
  parser.add_argument(
    "--skip-tuning",
    dest="skip_tuning",
    default=False,
    action="store_true",
    help="Skip tuning and retrain from the best trial's parameters",
  )

  args = parser.parse_args(argv)
  args.config_path = os.path.abspath(args.config_path)
  return vars(args)


def read_yaml(fpath: str | os.PathLike[str]) -> dict:
  """Read a YAML config mapping without interpreting its values."""
  with open(fpath, encoding="utf-8") as file:
    data = yaml.safe_load(file)
  if not isinstance(data, dict):
    raise ValueError(f"Expected a top-level YAML mapping in {fpath}")
  return data


def read_pkl(fpath: str | os.PathLike[str]) -> dict:
  with open(fpath, "rb") as f:
    return pickle.load(f)
