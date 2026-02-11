# SPDX-FileCopyrightText: Copyright (c) 2023 - 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Visualize diffusion-model outputs on DrivAerML surface Zarr samples.

This mirrors the workflow of `interactive_infer_zarr.ipynb`, but uses the
diffusion sampler (reverse process) instead of a single forward pass.

Typical usage (recommended on HPC):
  torchrun --standalone --nproc_per_node=1 src/visualize_diffusion_on_zarr.py \
    --config-name transolver_surface_diffusion \
    run_id=surface/diffusion \
    data.train.data_path=./drivaer_data.processed.surface/train \
    data.val.data_path=./drivaer_data.processed.surface/val \
    +viz.sample_indices=[0,1,2] \
    +viz.deterministic=true

Outputs:
  Saves PNG screenshots under: {output_dir}/{run_id}/diffusion_viz/
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

import hydra
import omegaconf
from hydra.utils import instantiate
from omegaconf import DictConfig

from physicsnemo.datapipes.cae.transolver_datapipe import create_transolver_dataset
from physicsnemo.distributed import DistributedManager
from physicsnemo.utils import load_checkpoint

from diffusion_utils import DiffusionSchedule, make_schedule, sample as diffusion_sample


def _maybe_force_single_process_env() -> None:
    """
    If not running under torchrun/SLURM, set ENV vars so DistributedManager can
    initialize in a notebook-like single-process mode.
    """
    if (
        os.environ.get("RANK") is not None
        or os.environ.get("WORLD_SIZE") is not None
        or os.environ.get("SLURM_NPROCS") is not None
    ):
        return

    os.environ.setdefault("PHYSICSNEMO_DISTRIBUTED_INITIALIZATION_METHOD", "ENV")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "12355")


def _ensure_bnd(x: torch.Tensor) -> torch.Tensor:
    """Ensure tensor is shaped [B, N, D]."""
    # Some paths can accidentally add extra singleton dims; squeeze them.
    while x.dim() > 3 and x.shape[0] == 1:
        x = x.squeeze(0)
    if x.dim() == 2:
        x = x.unsqueeze(0)
    return x


def _coords_for_plot(batch: dict[str, torch.Tensor], cfg: DictConfig) -> np.ndarray:
    """
    Extract coords from embeddings and undo scale invariance for plotting.
    Note: translation invariance (COM subtraction) is not undone, but that does
    not affect aspect ratios.
    """
    coords_scaled = batch["embeddings"][0, :, :3].detach().cpu()
    coords = coords_scaled.clone()
    if bool(cfg.data.get("scale_invariance", False)):
        ref = torch.tensor(cfg.data.reference_scale, device=coords.device)
        coords = coords * ref
    return coords.numpy()


def _mean_std_clim(a: np.ndarray, k: float = 3.0) -> tuple[float, float]:
    mu = float(a.mean())
    sig = float(a.std())
    return mu - k * sig, mu + k * sig


def _plot_and_save_point_field(
    *,
    pv: Any,
    coords: np.ndarray,
    values: np.ndarray,
    title: str,
    out_png: Path,
    vmin: float | None = None,
    vmax: float | None = None,
    window_size: tuple[int, int] = (900, 650),
    dist_mult: float = 1.7,
    view_dir: tuple[float, float, float] = (-1.0, -1.0, 0.5),
    fov: float = 25.0,
) -> None:
    poly = pv.PolyData(coords)
    bounds = poly.bounds
    center = np.array(poly.center)
    dx = bounds[1] - bounds[0]
    dy = bounds[3] - bounds[2]
    dz = bounds[5] - bounds[4]
    diag = float(np.linalg.norm([dx, dy, dz]))

    mesh = pv.PolyData(coords)
    mesh["val"] = values

    p = pv.Plotter(off_screen=True, window_size=window_size)
    p.add_mesh(
        mesh,
        scalars="val",
        cmap="jet",
        clim=(vmin, vmax) if (vmin is not None and vmax is not None) else None,
        point_size=3,
        render_points_as_spheres=True,
    )
    p.add_title(title)

    p.disable_parallel_projection()
    p.camera.view_angle = fov

    v = np.array(view_dir, dtype=float)
    v /= np.linalg.norm(v)
    pos = center + (dist_mult * diag) * v
    p.camera_position = (pos, center, (0, 0, 1))
    p.reset_camera_clipping_range()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    p.screenshot(str(out_png))
    p.close()


def _get_viz_cfg(cfg: DictConfig) -> dict[str, Any]:
    viz = getattr(cfg, "viz", None)
    if viz is None:
        return {}
    # Convert to plain dict to make downstream handling consistent.
    return omegaconf.OmegaConf.to_container(viz, resolve=True)  # type: ignore[return-value]


def _make_diffusion_schedule(
    cfg: DictConfig, device: torch.device, dtype: torch.dtype = torch.float32
) -> DiffusionSchedule:
    dcfg = cfg.diffusion
    return make_schedule(
        schedule=str(dcfg.schedule),
        timesteps=int(dcfg.timesteps),
        beta_start=float(dcfg.beta_start),
        beta_end=float(dcfg.beta_end),
        device=device,
        dtype=dtype,
    )


def _maybe_fix_model_dims_for_diffusion(cfg: DictConfig) -> None:
    """
    train_diffusion.py augments the Transolver inputs:
    - fx: append timestep embedding (t_embed_dim)
    - embeddings: append x_t (out_dim channels)

    We must instantiate the same model shape at inference time.
    """
    with omegaconf.open_dict(cfg):
        cfg.model.functional_dim = 2 + int(cfg.diffusion.t_embed_dim)
        cfg.model.embedding_dim = 6 + int(cfg.model.out_dim)


def visualize(cfg: DictConfig) -> None:
    _maybe_force_single_process_env()
    DistributedManager.initialize()
    dist_manager = DistributedManager()

    if not hasattr(cfg, "diffusion"):
        raise ValueError("Expected config to have a `diffusion` section (use transolver_surface_diffusion).")

    # Ensure model dims match diffusion conditioning
    _maybe_fix_model_dims_for_diffusion(cfg)

    # Model + checkpoint
    model = instantiate(cfg.model, _convert_="partial")
    model.to(dist_manager.device)

    checkpoint_root = cfg.checkpoint_dir if cfg.checkpoint_dir is not None else cfg.output_dir
    ckpt_dir = f"{checkpoint_root}/{cfg.run_id}/checkpoints"
    load_checkpoint(path=ckpt_dir, models=model, device=dist_manager.device)
    model.eval()

    # Diffusion schedule
    schedule = _make_diffusion_schedule(cfg, device=dist_manager.device)

    # Normalization (mean/std) for the datapipe
    norm_dir = getattr(cfg.data, "normalization_dir", ".")
    norm_file = Path(norm_dir) / "surface_fields_normalization.npz"
    norm_data = np.load(str(norm_file))
    surface_factors = {
        "mean": torch.from_numpy(norm_data["mean"]).to(dist_manager.device),
        "std": torch.from_numpy(norm_data["std"]).to(dist_manager.device),
    }

    # Notebook-style stability: avoid multiprocess DataLoader by default
    with omegaconf.open_dict(cfg):
        cfg.data.use_dataloader = False
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False

    # Select which samples to visualize
    viz_cfg = _get_viz_cfg(cfg)
    phase = str(viz_cfg.get("phase", "val"))

    sample_indices = viz_cfg.get("sample_indices", None)
    if sample_indices is None:
        start = int(viz_cfg.get("start_index", 0))
        num = int(viz_cfg.get("num_samples", 1))
        sample_indices = list(range(start, start + num))
    else:
        sample_indices = list(sample_indices)

    deterministic = bool(viz_cfg.get("deterministic", True))
    seed = int(viz_cfg.get("seed", 0))
    torch.manual_seed(seed)

    to_physical = bool(viz_cfg.get("to_physical", False))

    out_dir = Path(viz_cfg.get("out_dir", f"{cfg.output_dir}/{cfg.run_id}/diffusion_viz"))

    dataset = create_transolver_dataset(
        cfg.data,
        phase=phase,
        surface_factors=surface_factors,
        volume_factors=None,
    )

    try:
        import pyvista as pv  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "pyvista is required for visualization. Install pyvista+vtk in your environment."
        ) from e

    for idx in sample_indices:
        batch = dataset[idx]
        batch["fx"] = _ensure_bnd(batch["fx"]).to(dist_manager.device)
        batch["embeddings"] = _ensure_bnd(batch["embeddings"]).to(dist_manager.device)
        batch["fields"] = _ensure_bnd(batch["fields"]).to(dist_manager.device)

        if "air_density" in batch:
            batch["air_density"] = batch["air_density"].to(dist_manager.device)
        if "stream_velocity" in batch:
            batch["stream_velocity"] = batch["stream_velocity"].to(dist_manager.device)

        pred, metrics, extras = diffusion_sample(
            batch=batch,
            model=model,
            datapipe=dataset,
            diffusion_cfg=cfg.diffusion,
            diffusion_schedule=schedule,
            precision=str(cfg.precision),
            dist_manager=dist_manager,
            deterministic=deterministic,
        )

        tgt = extras["unscaled_target"]

        # Optional: convert from dimensionless back to physical stress/pressure
        if to_physical and "stream_velocity" in batch and "air_density" in batch:
            rho = batch["air_density"]
            U = batch["stream_velocity"]
            scale = (rho * (U**2)).view(-1, 1, 1)
            pred = pred * scale
            tgt = tgt * scale

        pred_p = pred[0, :, 0].detach().float().cpu().numpy()
        tgt_p = tgt[0, :, 0].detach().float().cpu().numpy()

        pred_shear = torch.linalg.norm(pred[0, :, 1:4], dim=-1).detach().float().cpu().numpy()
        tgt_shear = torch.linalg.norm(tgt[0, :, 1:4], dim=-1).detach().float().cpu().numpy()

        coords = _coords_for_plot(batch, cfg)

        # Use shared clim derived from GT+pred for fair comparison.
        p_vmin, p_vmax = _mean_std_clim(np.concatenate([tgt_p, pred_p]), k=3.0)
        s_vmin, s_vmax = _mean_std_clim(np.concatenate([tgt_shear, pred_shear]), k=3.0)

        sample_dir = out_dir / f"{phase}_idx_{idx}"

        _plot_and_save_point_field(
            pv=pv,
            coords=coords,
            values=tgt_p,
            title=f"GT Pressure (idx={idx})",
            out_png=sample_dir / "pressure_gt.png",
            vmin=p_vmin,
            vmax=p_vmax,
        )
        _plot_and_save_point_field(
            pv=pv,
            coords=coords,
            values=pred_p,
            title=f"Pred Pressure (idx={idx})",
            out_png=sample_dir / "pressure_pred.png",
            vmin=p_vmin,
            vmax=p_vmax,
        )
        _plot_and_save_point_field(
            pv=pv,
            coords=coords,
            values=np.abs(pred_p - tgt_p),
            title=f"Abs Error Pressure (idx={idx})",
            out_png=sample_dir / "pressure_abs_error.png",
            vmin=0.0,
            vmax=float(np.abs(pred_p - tgt_p).mean() + 3.0 * np.abs(pred_p - tgt_p).std()),
        )

        _plot_and_save_point_field(
            pv=pv,
            coords=coords,
            values=tgt_shear,
            title=f"GT Shear |tau| (idx={idx})",
            out_png=sample_dir / "shear_gt.png",
            vmin=s_vmin,
            vmax=s_vmax,
        )
        _plot_and_save_point_field(
            pv=pv,
            coords=coords,
            values=pred_shear,
            title=f"Pred Shear |tau| (idx={idx})",
            out_png=sample_dir / "shear_pred.png",
            vmin=s_vmin,
            vmax=s_vmax,
        )
        _plot_and_save_point_field(
            pv=pv,
            coords=coords,
            values=np.abs(pred_shear - tgt_shear),
            title=f"Abs Error Shear |tau| (idx={idx})",
            out_png=sample_dir / "shear_abs_error.png",
            vmin=0.0,
            vmax=float(np.abs(pred_shear - tgt_shear).mean() + 3.0 * np.abs(pred_shear - tgt_shear).std()),
        )

        # Print a compact metric summary
        metric_items = {k: float(v.detach().cpu()) for k, v in metrics.items()}
        print(f"[idx={idx}] metrics:", metric_items)
        print(f"[idx={idx}] saved visualizations to: {sample_dir}")


@hydra.main(
    version_base=None, config_path="conf", config_name="transolver_surface_diffusion"
)
def launch(cfg: DictConfig) -> None:
    visualize(cfg)


if __name__ == "__main__":
    launch()

