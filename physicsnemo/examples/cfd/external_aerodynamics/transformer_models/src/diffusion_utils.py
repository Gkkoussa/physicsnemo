"""
Diffusion utilities for Transolver diffusion training.

Provides:
- beta schedules (linear, cosine)
- precomputed alpha/alpha_bar tensors
- timestep sampling
- q_sample (forward noising)
- helpers to convert between x0/xt/eps
- sinusoidal timestep embeddings
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch


ScheduleType = Literal["linear", "cosine"]


@dataclass(frozen=True)
class DiffusionSchedule:
    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bars: torch.Tensor


def make_beta_schedule(
    schedule: ScheduleType,
    timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Create a beta schedule.
    - linear: linearly spaced between beta_start and beta_end
    - cosine: cosine schedule from Improved DDPM
    """
    if schedule == "linear":
        betas = torch.linspace(beta_start, beta_end, timesteps, device=device, dtype=dtype)
        return betas

    if schedule == "cosine":
        # Cosine schedule per Nichol & Dhariwal (Improved DDPM)
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps, device=device, dtype=dtype) / timesteps
        s = 0.008
        f = torch.cos(((t + s) / (1 + s)) * math.pi * 0.5) ** 2
        alpha_bar = f / f[0]
        betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
        return torch.clamp(betas, 0.0, 0.999)

    raise ValueError(f"Unknown schedule: {schedule}")


def make_schedule(
    schedule: ScheduleType,
    timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> DiffusionSchedule:
    betas = make_beta_schedule(schedule, timesteps, beta_start, beta_end, device, dtype)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return DiffusionSchedule(betas=betas, alphas=alphas, alpha_bars=alpha_bars)


def sample_timesteps(
    batch_size: int,
    timesteps: int,
    device: torch.device,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Uniformly sample timesteps in [0, timesteps-1]."""
    return torch.randint(0, timesteps, (batch_size,), device=device, dtype=dtype)


def extract(
    a: torch.Tensor,
    t: torch.Tensor,
    x_shape: torch.Size,
) -> torch.Tensor:
    """
    Extract t-indexed values from a 1-D tensor `a` and reshape to broadcast over `x_shape`.
    """
    out = a.gather(0, t)
    return out.view(-1, *([1] * (len(x_shape) - 1)))


def q_sample(
    x0: torch.Tensor,
    t: torch.Tensor,
    schedule: DiffusionSchedule,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Forward diffusion: x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
    Returns (x_t, noise)
    """
    if noise is None:
        noise = torch.randn_like(x0)
    sqrt_alpha_bar = torch.sqrt(extract(schedule.alpha_bars, t, x0.shape))
    sqrt_one_minus = torch.sqrt(1.0 - extract(schedule.alpha_bars, t, x0.shape))
    xt = sqrt_alpha_bar * x0 + sqrt_one_minus * noise
    return xt, noise


def predict_x0_from_eps(
    xt: torch.Tensor,
    t: torch.Tensor,
    eps: torch.Tensor,
    schedule: DiffusionSchedule,
) -> torch.Tensor:
    """Reconstruct x0 from xt and eps."""
    sqrt_alpha_bar = torch.sqrt(extract(schedule.alpha_bars, t, xt.shape)).clamp(min=1e-6)
    sqrt_one_minus = torch.sqrt(1.0 - extract(schedule.alpha_bars, t, xt.shape))
    return (xt - sqrt_one_minus * eps) / sqrt_alpha_bar


def predict_eps_from_x0(
    xt: torch.Tensor,
    t: torch.Tensor,
    x0: torch.Tensor,
    schedule: DiffusionSchedule,
) -> torch.Tensor:
    """Compute eps given xt and x0."""
    sqrt_alpha_bar = torch.sqrt(extract(schedule.alpha_bars, t, xt.shape))
    sqrt_one_minus = torch.sqrt(1.0 - extract(schedule.alpha_bars, t, xt.shape))
    return (xt - sqrt_alpha_bar * x0) / sqrt_one_minus


def timestep_embedding(
    t: torch.Tensor,
    dim: int,
    max_period: int = 10000,
) -> torch.Tensor:
    """
    Sinusoidal timestep embeddings.
    t: (B,) integer timesteps
    returns: (B, dim)
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=t.device) / half
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def p_mean_variance_from_eps(
    xt: torch.Tensor,
    t: torch.Tensor,
    eps: torch.Tensor,
    schedule: DiffusionSchedule,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute DDPM posterior mean/variance for p(x_{t-1} | x_t) given eps prediction.

    Returns:
      mean: (B, N, C)
      var:  (B, 1, 1) broadcastable to xt
      x0_pred: (B, N, C)
    """
    # x0 reconstruction from eps
    x0_pred = predict_x0_from_eps(xt, t, eps, schedule)

    # Scalars at timestep t
    betas_t = extract(schedule.betas, t, xt.shape)
    alphas_t = extract(schedule.alphas, t, xt.shape)
    alpha_bars_t = extract(schedule.alpha_bars, t, xt.shape)

    # alpha_bar_{t-1} (define as 1 at t==0 for convenience)
    alpha_bars_prev = schedule.alpha_bars
    t_prev = torch.clamp(t - 1, min=0)
    alpha_bars_t_prev = extract(alpha_bars_prev, t_prev, xt.shape)
    alpha_bars_t_prev = torch.where(
        (t == 0).view(-1, *([1] * (len(xt.shape) - 1))),
        torch.ones_like(alpha_bars_t_prev),
        alpha_bars_t_prev,
    )

    # Posterior variance: beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
    posterior_var = betas_t * (1.0 - alpha_bars_t_prev) / (1.0 - alpha_bars_t)

    # Posterior mean in x0 form
    coef1 = betas_t * torch.sqrt(alpha_bars_t_prev) / (1.0 - alpha_bars_t)
    coef2 = (1.0 - alpha_bars_t_prev) * torch.sqrt(alphas_t) / (1.0 - alpha_bars_t)
    mean = coef1 * x0_pred + coef2 * xt

    return mean, posterior_var, x0_pred


@torch.no_grad()
def sample(
    *,
    batch: dict[str, torch.Tensor],
    model: torch.nn.Module,
    datapipe: Any,
    diffusion_cfg: Any,
    diffusion_schedule: DiffusionSchedule,
    precision: str = "float32",
    dist_manager: Any | None = None,
    deterministic: bool = False,
    noise: torch.Tensor | None = None,
    return_intermediates: bool = False,
    intermediates_t: list[int] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    """
    Reverse-process sampling for the Transolver diffusion setup used in train_diffusion.py.

    This is a *conditional* DDPM sampler:
    - Conditioning inputs (geometry/features) come from the datapipe: `batch["fx"]`, `batch["embeddings"]`
    - The noised quantity `x_t` is concatenated to embeddings (per-point) each step.
    - The timestep embedding is concatenated to fx (per-point) each step.

    Args:
      batch: A single batch from the transolver datapipe/dataloader. Must contain:
        - "fx": (B,N,2) base functional inputs
        - "embeddings": (B,N,6) base embeddings (coords + normals by default)
        - "fields": (B,N,4) clean target fields (used for shape + optional metrics)
      model: The diffusion model (Transolver configured with augmented input dims).
      datapipe: TransolverDataPipe instance (needed for unscale_model_targets + model_type).
      diffusion_cfg: Hydra/omegaconf-like config with attributes: timesteps, t_embed_dim, predict.
      diffusion_schedule: Precomputed DiffusionSchedule.
      precision: One of float32/float16/bfloat16/float8; used to match training casts.
      dist_manager: Optional DistributedManager; if None, metrics are computed locally (no all-reduce).
      deterministic: If True, do not add noise when sampling (ancestral sampler -> mean-only).
      noise: Optional initial noise for x_T (shape B,N,C). If None, uses randn_like(fields).
      return_intermediates: If True, returns selected intermediate x0_pred (normalized) snapshots.
      intermediates_t: Timesteps to snapshot (e.g. [999, 500, 0]). Defaults to [T-1, T//2, 0].

    Returns:
      unscaled_x0_pred: Tensor in the same "unscaled" space as base Transolver metrics expect.
      metrics: Dict of metrics comparing unscaled prediction vs unscaled target.
      extras: Dict with debug tensors (x0_pred_norm, x0_target_norm, intermediates, etc.).
    """
    # Local imports to avoid any accidental circular imports at module import time.
    from metrics import metrics_fn_surface, metrics_fn_volume
    from utils import tensorwise

    # Minimal casting helper (matches training behavior without depending on train.py)
    def _cast(x: torch.Tensor, *, precision: str) -> torch.Tensor:
        if precision in ("float16", "fp16"):
            return x.half()
        if precision in ("bfloat16", "bf16"):
            return x.bfloat16()
        # float8 is handled by TE in training; keep fp32 here to avoid TE dependency.
        return x.float()

    features = batch["fx"]
    embeddings = batch["embeddings"]
    x0_target = batch["fields"]

    # Cast to requested precision; keep diffusion math stable in fp32 where necessary.
    features = _cast(features, precision=precision)
    embeddings = _cast(embeddings, precision=precision)
    x0_target = _cast(x0_target, precision=precision)

    B, N, C = x0_target.shape
    T = int(getattr(diffusion_cfg, "timesteps"))
    t_embed_dim = int(getattr(diffusion_cfg, "t_embed_dim"))
    predict = str(getattr(diffusion_cfg, "predict"))

    if intermediates_t is None:
        intermediates_t = [T - 1, T // 2, 0]
    intermediates: dict[int, torch.Tensor] = {}
    intermediates_unscaled: dict[int, torch.Tensor] = {}
    xt_intermediates: dict[int, torch.Tensor] = {}
    xt_intermediates_unscaled: dict[int, torch.Tensor] = {}
    xt_intermediates: dict[int, torch.Tensor] = {}
    xt_intermediates_unscaled: dict[int, torch.Tensor] = {}

    # Determine modes for unscale/metrics
    model_type = getattr(getattr(datapipe, "config", None), "model_type", "surface")
    if model_type == "combined":
        modes: list[str] = ["surface", "volume"]
    elif model_type == "volume":
        modes = ["volume"]
    else:
        modes = ["surface"]
    factor_type: str | list[str] = modes[0] if len(modes) == 1 else modes

    # Initialize x_T
    if noise is None:
        x_t = torch.randn_like(x0_target)
    else:
        x_t = noise.to(device=x0_target.device, dtype=x0_target.dtype)

    # Reverse diffusion loop
    for tval in reversed(range(T)):
        t = torch.full((B,), tval, device=x_t.device, dtype=torch.long)

        # Log current noisy xt if requested
        if return_intermediates and tval in set(intermediates_t):
            xt_det = x_t.detach().clone()
            xt_intermediates[tval] = xt_det
            xt_un = tensorwise(datapipe.unscale_model_targets)(
                xt_det,
                air_density=air_density,
                stream_velocity=stream_velocity,
                factor_type=factor_type,
            )
            xt_intermediates_unscaled[tval] = xt_un

        # Conditioning on timestep: concat to fx
        t_emb = timestep_embedding(t, t_embed_dim).to(features.dtype)  # (B, D)
        t_emb = t_emb.unsqueeze(1).expand(-1, N, -1)  # (B, N, D)
        fx_t = torch.cat([features, t_emb], dim=-1)

        # Conditioning on current noised field: concat to embeddings
        emb_t = torch.cat([embeddings, x_t.to(embeddings.dtype)], dim=-1)

        # Model prediction (Transolver path)
        model_out = model(fx=fx_t, embedding=emb_t)

        if predict == "epsilon":
            eps_pred = model_out.to(x_t.dtype)
            mean, var, x0_pred = p_mean_variance_from_eps(x_t, t, eps_pred, diffusion_schedule)
        elif predict == "x0":
            x0_pred = model_out.to(x_t.dtype)
            eps_pred = predict_eps_from_x0(x_t, t, x0_pred, diffusion_schedule)
            mean, var, _ = p_mean_variance_from_eps(x_t, t, eps_pred, diffusion_schedule)
        else:
            raise ValueError("diffusion.predict must be either 'epsilon' or 'x0'")

        if return_intermediates and tval in set(intermediates_t):
            x0p = x0_pred.detach().clone()
            intermediates[tval] = x0p
            x0p_un = tensorwise(datapipe.unscale_model_targets)(
                x0p,
                air_density=air_density,
                stream_velocity=stream_velocity,
                factor_type=factor_type,
            )
            intermediates_unscaled[tval] = x0p_un

        if tval == 0:
            # Final denoised prediction
            x_t = x0_pred
            break

        if deterministic:
            z = torch.zeros_like(x_t)
        else:
            z = torch.randn_like(x_t)

        x_t = mean + torch.sqrt(torch.clamp(var, min=1e-20)) * z

    x0_pred_norm = x_t  # final prediction in normalized space

    air_density = batch.get("air_density", None)
    stream_velocity = batch.get("stream_velocity", None)

    unscaled_pred = tensorwise(datapipe.unscale_model_targets)(
        x0_pred_norm,
        air_density=air_density,
        stream_velocity=stream_velocity,
        factor_type=factor_type,
    )
    unscaled_tgt = tensorwise(datapipe.unscale_model_targets)(
        x0_target,
        air_density=air_density,
        stream_velocity=stream_velocity,
        factor_type=factor_type,
    )

    # Compute metrics locally (no all-reduce) unless a DistributedManager is provided upstream
    if modes == ["surface"]:
        metrics = metrics_fn_surface(unscaled_pred, unscaled_tgt, dist_manager)  # type: ignore[arg-type]
    elif modes == ["volume"]:
        metrics = metrics_fn_volume(unscaled_pred, unscaled_tgt, dist_manager)  # type: ignore[arg-type]
    else:
        # combined: compute both and merge
        surf = metrics_fn_surface(unscaled_pred[0], unscaled_tgt[0], dist_manager)  # type: ignore[index,arg-type]
        vol = metrics_fn_volume(unscaled_pred[1], unscaled_tgt[1], dist_manager)  # type: ignore[index,arg-type]
        metrics = {**surf, **vol}

    extras: dict[str, Any] = {
        "x0_pred_norm": x0_pred_norm,
        "x0_target_norm": x0_target,
        "unscaled_pred": unscaled_pred,
        "unscaled_target": unscaled_tgt,
    }
    if return_intermediates:
        extras["intermediates_x0_pred_norm"] = intermediates
        extras["intermediates_x0_pred"] = intermediates_unscaled
        extras["intermediates_xt_norm"] = xt_intermediates
        extras["intermediates_xt"] = xt_intermediates_unscaled

    return unscaled_pred, metrics, extras


# -----------------------------
# Visualization helpers
# -----------------------------

def write_diffusion_gif(
    intermediates: dict[int, torch.Tensor] | list[tuple[int, torch.Tensor]],
    coords: np.ndarray,
    out_path: str,
    field_idx: int = 0,
    clim: tuple[float, float] | None = None,
    dist_mult: float = 1.7,
    view_dir: tuple[float, float, float] = (-1.0, -1.0, 0.5),
    fov: float = 25.0,
    window_size: tuple[int, int] = (800, 600),
) -> None:
    """
    Render a GIF of the forward diffusion (or denoising) process over saved intermediates.

    Args:
        intermediates: Mapping timestep -> tensor shaped (B, N, C) in *normalized* space.
        coords:        N x 3 numpy array of point locations (aligned with intermediates).
        out_path:      Path to write the GIF.
        field_idx:     Channel to visualize (0=pressure).
        clim:          Optional (vmin, vmax); if None, uses mean±3σ over all frames.
        dist_mult:     Camera distance multiplier (see notebook helper).
        view_dir:      Camera look direction.
        fov:           Field of view in degrees.
        window_size:   PyVista window size.
    """

    try:
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover - visualization only
        raise ImportError("pyvista is required for GIF export") from exc

    pv.set_jupyter_backend("static")

    # Normalize intermediates to a sorted list
    if isinstance(intermediates, dict):
        frames = sorted(intermediates.items(), key=lambda kv: kv[0], reverse=True)
    else:
        frames = sorted(intermediates, key=lambda kv: kv[0], reverse=True)

    # append final frame several times to linger
    if frames:
        final_t, final_tensor = frames[-1]
        linger = 8  # number of extra frames to hold the final view
        frames = frames + [(final_t, final_tensor)] * linger

    # Collect scalars for clims
    vals = []
    for _, tensor in frames:
        arr = tensor[0, :, field_idx].detach().cpu().numpy()
        vals.append(arr)
    all_vals = np.concatenate(vals)

    if clim is None:
        mu, sig = float(all_vals.mean()), float(all_vals.std())
        vmin, vmax = mu - 3 * sig, mu + 3 * sig
    else:
        vmin, vmax = clim

    poly = pv.PolyData(coords)
    bounds = poly.bounds
    center = np.array(poly.center)
    diag = float(np.linalg.norm([
        bounds[1] - bounds[0],
        bounds[3] - bounds[2],
        bounds[5] - bounds[4],
    ]))

    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.disable_parallel_projection()
    plotter.camera.view_angle = fov
    v = np.array(view_dir, dtype=float)
    v /= np.linalg.norm(v)
    pos = center + (dist_mult * diag) * v
    plotter.camera_position = (pos, center, (0, 0, 1))

    # Create a persistent mesh and update scalars each frame.
    mesh = pv.PolyData(coords)
    mesh["val"] = frames[0][1][0, :, field_idx].detach().cpu().numpy()
    plotter.add_mesh(
        mesh,
        scalars="val",
        cmap="jet",
        clim=(vmin, vmax),
        point_size=3,
        render_points_as_spheres=True,
    )
    plotter.add_title(f"t={frames[0][0]}")

    plotter.open_gif(out_path)
    plotter.render()
    plotter.write_frame()

    for tval, tensor in frames[1:]:
        values = tensor[0, :, field_idx].detach().cpu().numpy()
        mesh["val"] = values
        plotter.update_scalars(values, mesh=mesh)
        plotter.add_title(f"t={tval}")
        plotter.render()
        plotter.write_frame()

    plotter.close()


# --------------------------------------------------------------------------- #
# Fast(er) DDIM-style sampler with timestep striding                         #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sample_ddim(
    *,
    batch: dict[str, torch.Tensor],
    model: torch.nn.Module,
    datapipe: Any,
    diffusion_cfg: Any,
    diffusion_schedule: DiffusionSchedule,
    num_steps: int = 50,
    eta: float = 0.0,
    t_start: int | None = None,
    precision: str = "float32",
    dist_manager: Any | None = None,
    return_intermediates: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    """
    Faster DDIM-style sampler with strided timesteps.

    Args:
      num_steps: number of reverse steps (<< full timesteps).
      eta: stochasticity (0.0 = deterministic DDIM, >0 adds noise).
      t_start: optional starting timestep; defaults to T-1.
    """
    from metrics import metrics_fn_surface, metrics_fn_volume
    from utils import tensorwise

    def _cast(x: torch.Tensor, *, precision: str) -> torch.Tensor:
        if precision in ("float16", "fp16"):
            return x.half()
        if precision in ("bfloat16", "bf16"):
            return x.bfloat16()
        return x.float()

    features = _cast(batch["fx"], precision=precision)
    embeddings = _cast(batch["embeddings"], precision=precision)
    x0_target = _cast(batch["fields"], precision=precision)

    B, N, C = x0_target.shape
    T = int(getattr(diffusion_cfg, "timesteps"))
    t_embed_dim = int(getattr(diffusion_cfg, "t_embed_dim"))
    predict = str(getattr(diffusion_cfg, "predict"))

    # Timesteps to use (inclusive of 0)
    t_start = T - 1 if t_start is None else int(t_start)
    t_list = torch.linspace(t_start, 0, num_steps, device=x0_target.device, dtype=torch.long)
    t_list = torch.unique(t_list)
    t_list, _ = torch.sort(t_list, descending=True)

    # Initialize x_{t_start}
    x_t = torch.randn_like(x0_target)

    # Determine modes and factor_type once
    model_type = getattr(getattr(datapipe, "config", None), "model_type", "surface")
    if model_type == "combined":
        modes: list[str] = ["surface", "volume"]
    elif model_type == "volume":
        modes = ["volume"]
    else:
        modes = ["surface"]
    factor_type: str | list[str] = modes[0] if len(modes) == 1 else modes

    intermediates: dict[int, torch.Tensor] = {}
    intermediates_unscaled: dict[int, torch.Tensor] = {}
    xt_intermediates: dict[int, torch.Tensor] = {}
    xt_intermediates_unscaled: dict[int, torch.Tensor] = {}

    for idx, tval in enumerate(t_list):
        t = torch.full((B,), int(tval.item()), device=x_t.device, dtype=torch.long)

        # Log current noisy xt if requested
        if return_intermediates:
            key = int(tval.item())
            xt_det = x_t.detach().clone()
            xt_intermediates[key] = xt_det
            xt_un = tensorwise(datapipe.unscale_model_targets)(
                xt_det,
                air_density=batch.get("air_density", None),
                stream_velocity=batch.get("stream_velocity", None),
                factor_type=factor_type,
            )
            xt_intermediates_unscaled[key] = xt_un

        # timestep embedding
        t_emb = timestep_embedding(t, t_embed_dim).to(features.dtype)
        t_emb = t_emb.unsqueeze(1).expand(-1, N, -1)
        fx_t = torch.cat([features, t_emb], dim=-1)

        # concat current x_t to embeddings
        emb_t = torch.cat([embeddings, x_t.to(embeddings.dtype)], dim=-1)

        model_out = model(fx=fx_t, embedding=emb_t)

        if predict == "epsilon":
            eps_pred = model_out.to(x_t.dtype)
            x0_pred = predict_x0_from_eps(x_t, t, eps_pred, diffusion_schedule)
        elif predict == "x0":
            x0_pred = model_out.to(x_t.dtype)
            eps_pred = predict_eps_from_x0(x_t, t, x0_pred, diffusion_schedule)
        else:
            raise ValueError("diffusion.predict must be either 'epsilon' or 'x0'")

        if return_intermediates:
            key = int(tval.item())
            x0p = x0_pred.detach().clone()
            intermediates[key] = x0p
            x0p_un = tensorwise(datapipe.unscale_model_targets)(
                x0p,
                air_density=batch.get("air_density", None),
                stream_velocity=batch.get("stream_velocity", None),
                factor_type=factor_type,
            )
            intermediates_unscaled[key] = x0p_un

        if int(tval.item()) == 0:
            x_t = x0_pred
            break

        # DDIM update
        t_prev = torch.full_like(t, int(t_list[min(idx + 1, len(t_list) - 1)].item()))
        alpha_bar_t = extract(diffusion_schedule.alpha_bars, t, x_t.shape)
        alpha_bar_prev = extract(diffusion_schedule.alpha_bars, t_prev, x_t.shape)

        sigma = (
            eta
            * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t))
            * torch.sqrt(1 - alpha_bar_t / alpha_bar_prev)
        )
        noise = torch.randn_like(x_t) if eta > 0 else torch.zeros_like(x_t)

        x_t = (
            torch.sqrt(alpha_bar_prev) * x0_pred
            + torch.sqrt(torch.clamp(1 - alpha_bar_prev - sigma**2, min=0.0)) * eps_pred
            + sigma * noise
        )

    x0_pred_norm = x_t

    air_density = batch.get("air_density", None)
    stream_velocity = batch.get("stream_velocity", None)

    unscaled_pred = tensorwise(datapipe.unscale_model_targets)(
        x0_pred_norm,
        air_density=air_density,
        stream_velocity=stream_velocity,
        factor_type=factor_type,
    )
    unscaled_tgt = tensorwise(datapipe.unscale_model_targets)(
        x0_target,
        air_density=air_density,
        stream_velocity=stream_velocity,
        factor_type=factor_type,
    )

    if modes == ["surface"]:
        metrics = metrics_fn_surface(unscaled_pred, unscaled_tgt, dist_manager)  # type: ignore[arg-type]
    elif modes == ["volume"]:
        metrics = metrics_fn_volume(unscaled_pred, unscaled_tgt, dist_manager)  # type: ignore[arg-type]
    else:
        surf = metrics_fn_surface(unscaled_pred[0], unscaled_tgt[0], dist_manager)  # type: ignore[index,arg-type]
        vol = metrics_fn_volume(unscaled_pred[1], unscaled_tgt[1], dist_manager)  # type: ignore[index,arg-type]
        metrics = {**surf, **vol}

    extras: dict[str, Any] = {
        "x0_pred_norm": x0_pred_norm,
        "x0_target_norm": x0_target,
        "unscaled_pred": unscaled_pred,
        "unscaled_target": unscaled_tgt,
    }
    if return_intermediates:
        extras["intermediates_x0_pred_norm"] = intermediates
        extras["intermediates_x0_pred"] = intermediates_unscaled
        extras["intermediates_xt_norm"] = xt_intermediates
        extras["intermediates_xt"] = xt_intermediates_unscaled

    return unscaled_pred, metrics, extras
