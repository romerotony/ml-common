import pathlib

import matplotlib.pyplot as plt
import plotly.graph_objects as go


def save_plot_html(fig: go.Figure, output_path: str, print_name: str = "Plot"):
  #
  path = pathlib.Path(output_path)
  #
  path = path.with_suffix(".html")
  #
  path.parent.mkdir(parents=True, exist_ok=True)
  #
  fig.write_html(
    str(path),
    include_plotlyjs="cdn",
    include_mathjax="cdn",
    config={"responsive": True},
  )
  print(f"Saved {print_name}: {path}")


def plot_test_results(plot_dict: dict, fig: go.Figure | None = None) -> go.Figure:
  if fig is None:
    fig = go.Figure()
  split_label = plot_dict.get("split_label", "Test")
  #
  fig.add_trace(
    go.Scatter(
      x=plot_dict["train_x"],
      y=plot_dict["train_y"],
      name="Training Data",
      mode="markers",
      marker=dict(color="black"),
    )
  )
  fig.add_trace(
    go.Scatter(
      x=plot_dict["test_x"],
      y=plot_dict["test_y"],
      name=f"{split_label} Data",
      mode="markers",
      marker=dict(
        color=plot_dict["test_metric"],
        showscale=True,
        size=15,
        opacity=0.7,
        line=dict(color="rgba(0, 0, 0, 0.75)", width=1),
        colorbar=dict(
          len=0.75,
          title=dict(text=plot_dict.get("test_metric_label", f"{split_label} Metric"), side="right"),
        ),
      ),
    ),
  )
  # Add title
  fig.update_layout(
    title=dict(text=plot_dict["title"], x=0.5, xanchor="center"),
    margin=dict(t=60),
  )
  # Update axes
  fig.update_xaxes(title=plot_dict["x_label"], type=plot_dict.get("x_scale", "linear"))
  fig.update_yaxes(title=plot_dict["y_label"], type=plot_dict.get("y_scale", "linear"))
  #
  fig.update_layout(autosize=True)

  return fig


def plot_3d(plot_dict: dict, fig: go.Figure | None = None) -> go.Figure:
  #
  fig = go.Figure(
    data=[
      go.Surface(x=plot_dict["x"], y=plot_dict["y"], z=plot_dict["z"], showscale=True, colorbar={})
    ]
  )
  # Add title
  fig.update_layout(
    title=dict(text=plot_dict["title"], x=0.5, xanchor="center"),
  )
  # Update axes
  fig.update_scenes(
    xaxis=dict(title=plot_dict["x_label"], type=plot_dict.get("x_scale", "linear")),
    yaxis=dict(title=plot_dict["y_label"], type=plot_dict.get("y_scale", "linear")),
    zaxis=dict(title=plot_dict["z_label"], type=plot_dict.get("z_scale", "linear")),
  )
  #
  fig.update_layout(
    autosize=True,
    margin=dict(l=0, r=0, t=60, b=0),
    scene_camera=dict(
      eye=dict(x=1.6, y=1.6, z=1.2),
    ),
  )

  return fig


def plot_shap_beeswarm(shap_plot_dict):
  import shap

  #
  path = pathlib.Path(shap_plot_dict["output_path"])
  #
  path = path.with_suffix(".png")
  path.parent.mkdir(parents=True, exist_ok=True)
  #
  explanation = shap.Explanation(
    values=shap_plot_dict["shap_vals"],
    data=shap_plot_dict["X_explain"].detach().cpu().numpy(),
    feature_names=shap_plot_dict["feature_names"],
  )
  #
  shap.plots.beeswarm(explanation, show=False)
  if "x_label" in shap_plot_dict:
    plt.xlabel(shap_plot_dict["x_label"])
  plt.title(shap_plot_dict["title"])
  plt.tight_layout()
  plt.savefig(path, dpi=300)
  plt.close()
  print(f"Saved Shapley Beeswarm: {path}")


def plot_heatmap(plot_dict: dict) -> None:
  path = pathlib.Path(plot_dict["output_path"]).with_suffix(".png")
  path.parent.mkdir(parents=True, exist_ok=True)

  fig, ax = plt.subplots()
  mesh = ax.pcolormesh(
    plot_dict["x"],
    plot_dict["y"],
    plot_dict["data"],
    cmap=plot_dict.get("cmap"),
    shading="auto",
  )
  ax.set_title(plot_dict["title"])
  ax.set_xlabel(plot_dict["x_label"])
  ax.set_ylabel(plot_dict["y_label"])
  ax.set_xscale(plot_dict.get("x_scale", "linear"))
  ax.set_yscale(plot_dict.get("y_scale", "linear"))

  colorbar = fig.colorbar(mesh, ax=ax)
  colorbar.set_label(plot_dict["colorbar_label"])

  fig.tight_layout()
  fig.savefig(path, dpi=300)
  plt.close(fig)
  print(f"Saved Heatmap: {path}")
