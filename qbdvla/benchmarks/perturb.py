"""Visual perturbations of a LIBERO scene: lighting, background textures, camera viewpoint, sensor noise.

Evaluation under visual shift only; no allocation run uses this module. A perturbation is drawn per
(seed, suite task, initial state) from a numpy ``Generator``, so every policy and every quantization configuration
sees the same perturbed scene in a given episode, on any machine, and the drawn parameters are stored in the
episode record. ``level`` scales the magnitudes (1 = moderate, 2 = strong; the ranges are in :func:`draw`).

LIBERO's environments rebuild the MuJoCo model at every ``reset`` (robosuite ``hard_reset``), so :func:`apply`
is called after ``reset`` + ``set_init_state`` of every episode and nothing has to be restored. The textures are
the ones that ship with LIBERO (``assets/textures``); nothing is downloaded.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

__all__ = ["KINDS", "draw", "apply", "noisy", "texture_files"]

KINDS = ("light", "texture", "camera", "noise")
#: background surfaces whose texture is replaced, recognised by the names of the geoms that use the material
SURFACES = ("table", "wall", "floor")
CAMERA = "agentview"          # the third-person camera; the wrist camera moves with the arm and is left alone
TABLE_CENTRE = (0.0, 0.0, 0.9)


def texture_files() -> list[str]:
    """Sorted paths of the 35 textures shipped with LIBERO (identical in every LIBERO install)."""
    roots = []
    try:
        import libero.libero as _libero  # type: ignore
        roots.append(os.path.join(os.path.dirname(_libero.__file__), "assets", "textures"))
    except Exception:  # pragma: no cover
        pass
    roots.append(os.path.expanduser("~/.cache/libero/assets/textures"))   # where the pip package keeps its assets
    for root in roots:
        if os.path.isdir(root):
            files = sorted(f for f in os.listdir(root) if f.lower().endswith(".png"))
            if files:
                return [os.path.join(root, f) for f in files]
    raise FileNotFoundError(f"no LIBERO textures found in {roots}")


def draw(kind: str, *, seed: int, task_id: int, episode: int, level: float = 1.0, n_textures: int = 35) -> dict[str, Any]:
    """Parameters of the perturbation of one episode (JSON-serialisable, platform independent)."""
    if kind not in KINDS:
        raise ValueError(f"perturbation {kind!r} not in {KINDS}")
    rng = np.random.default_rng([int(seed), int(task_id), int(episode), KINDS.index(kind)])
    level = float(level)
    p: dict[str, Any] = {"kind": kind, "level": level}
    if kind == "light":
        dev = level * rng.uniform(0.20, 0.35)                 # level 1: x0.65-0.80 or x1.20-1.35; level 2: x0.30-0.60 or x1.40-1.70
        p["intensity"] = float(1.0 - dev if rng.random() < 0.5 else 1.0 + dev)
        t = level * 0.10 * rng.uniform(-1.0, 1.0)            # warm (+) / cool (-) tint on the red and blue channels
        p["tint"] = [float(1.0 + t), 1.0, float(1.0 - t)]
        p["pos"] = [float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1.5, 1.5)), float(rng.uniform(2.5, 4.0))]
        p["shadow"] = True                                    # the moved light casts shadows (LIBERO renders none)
    elif kind == "texture":
        p["textures"] = {s: int(rng.integers(n_textures)) for s in SURFACES}
    elif kind == "camera":
        v = rng.normal(size=3); v /= np.linalg.norm(v)
        p["dpos"] = [float(x) for x in v * level * rng.uniform(0.5, 1.0) * 0.025]      # level 1: 1.25-2.5 cm
        a = rng.normal(size=3); a /= np.linalg.norm(a)
        p["axis"] = [float(x) for x in a]
        p["deg"] = float(level * rng.uniform(0.5, 1.0) * 2.5)                          # level 1: 1.25-2.5 degrees
    elif kind == "noise":
        p["sigma"] = float(level * 0.05)                      # Gaussian, on the [0, 1] intensity scale
        p["noise_seed"] = int(rng.integers(2 ** 31 - 1))
    return p


def _raw(sim):
    m = sim.model
    return getattr(m, "_model", m)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _surface_textures(raw) -> dict[str, list[int]]:
    """Texture ids of the table top, the walls and the floor, found through the geoms that use each material."""
    import mujoco
    out: dict[str, set[int]] = {s: set() for s in SURFACES}
    for g in range(raw.ngeom):
        mid = int(raw.geom_matid[g])
        if mid < 0:
            continue
        name = (mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
        if name == "floor":
            s = "floor"
        elif "wall" in name:
            s = "wall"
        elif "table" in name and "leg" not in name:
            s = "table"
        else:
            continue
        for t in np.atleast_1d(raw.mat_texid[mid]):
            if int(t) >= 0:
                out[s].add(int(t))
    return {s: sorted(v) for s, v in out.items()}


def _set_texture(raw, ctx, tex_id: int, path: str) -> None:
    from PIL import Image
    h, w = int(raw.tex_height[tex_id]), int(raw.tex_width[tex_id])
    nch = int(raw.tex_nchannel[tex_id]) if hasattr(raw, "tex_nchannel") else 3
    img = Image.open(path).convert("RGB")
    if h == 6 * w:                                            # cube texture stored as six stacked faces
        data = np.concatenate([np.asarray(img.resize((w, w), Image.BILINEAR))] * 6, axis=0)
    else:
        data = np.asarray(img.resize((w, h), Image.BILINEAR))
    if nch == 4:
        data = np.concatenate([data, np.full(data.shape[:2] + (1,), 255, np.uint8)], axis=2)
    elif nch != 3:
        raise ValueError(f"texture {tex_id} has {nch} channels")
    buf = raw.tex_data if hasattr(raw, "tex_data") else raw.tex_rgb
    adr = int(raw.tex_adr[tex_id])
    buf[adr:adr + h * w * nch] = np.ascontiguousarray(data, dtype=np.uint8).reshape(-1)
    import mujoco
    ctx.gl_ctx.make_current()             # robosuite's own upload_texture passes its model wrapper, which mujoco rejects
    mujoco.mjr_uploadTexture(raw, ctx.con, tex_id)


def apply(env, params: dict[str, Any]) -> dict[str, Any]:
    """Apply a drawn perturbation to the MuJoCo model of a LIBERO env (after ``reset`` and ``set_init_state``).
    Returns what was changed, for the episode record. ``noise`` changes nothing here (see :func:`noisy`)."""
    import mujoco
    kind = params["kind"]
    base = getattr(env, "env", env)
    sim = base.sim
    raw = _raw(sim)
    done: dict[str, Any] = {}
    if kind == "light":
        k = float(params["intensity"]); tint = np.asarray(params["tint"], dtype=np.float64)
        for arr in (raw.light_diffuse, raw.light_specular, raw.light_ambient):
            arr[:] = np.clip(arr * k * tint, 0.0, None)
        hl = raw.vis.headlight
        for name in ("diffuse", "specular", "ambient"):
            getattr(hl, name)[:] = np.clip(np.asarray(getattr(hl, name)) * k * tint, 0.0, None)
        if raw.nlight:
            pos = np.asarray(params["pos"], dtype=np.float64)
            d = np.asarray(TABLE_CENTRE) - pos
            raw.light_pos[0] = pos
            raw.light_dir[0] = d / np.linalg.norm(d)
            if params.get("shadow"):
                raw.light_castshadow[0] = 1
        done["n_lights"] = int(raw.nlight)
    elif kind == "texture":
        files = texture_files()
        ctx = sim._render_context_offscreen
        surf = _surface_textures(raw)
        used = {}
        for s, idx in params["textures"].items():
            path = files[int(idx) % len(files)]
            for tex_id in surf.get(s, []):
                _set_texture(raw, ctx, tex_id, path)
            used[s] = os.path.basename(path) if surf.get(s) else None
        done["files"] = used
    elif kind == "camera":
        cid = mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA)
        if cid < 0:
            raise RuntimeError(f"camera {CAMERA!r} not in the scene")
        half = np.deg2rad(float(params["deg"])) / 2.0
        q = np.concatenate([[np.cos(half)], np.sin(half) * np.asarray(params["axis"], dtype=np.float64)])
        raw.cam_pos[cid] = raw.cam_pos[cid] + np.asarray(params["dpos"], dtype=np.float64)
        new = _quat_mul(q, np.asarray(raw.cam_quat[cid], dtype=np.float64))
        raw.cam_quat[cid] = new / np.linalg.norm(new)
    elif kind != "noise":
        raise ValueError(f"perturbation {kind!r} not in {KINDS}")
    if kind != "noise":
        sim.forward()                                         # camera and light frames are computed in the forward pass
    return done


def noisy(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian sensor noise on a uint8 image (``sigma`` on the [0, 1] scale)."""
    out = img.astype(np.float32) + rng.normal(0.0, 255.0 * sigma, size=img.shape).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
