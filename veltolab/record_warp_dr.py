# Copyright 2026 VeltoLab (VeltoSim Warp), Apache License 2.0
"""Record a 4x4 GPU Domain Randomisation showcase (Shore 35A..98A) in one CUDA Graph.

Runs 16 parallel robot-leg worlds with per-world compiled TNM parameters
(m.geom_tpu batched across nworld=16), captures the 50 Hz RL step inside a single
wp.ScopedCapture() CUDA Graph, and exports synchronized .webp / .mp4 clips for README.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

# Minimal 5x7 bitmap font (zero external dependencies like Pillow)
FONT_5X7: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def make_leg_xml(shore_a: float) -> str:
    """Single compliant robot leg with a 36 mm TPU sole and passive horizontal forward spring."""
    return f"""
<mujoco model="veltosim_warp_dr_leg">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="discrete" solver="Newton"
          cone="elliptic" fricmix="min" impratio="5"/>

  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.34 0.36 0.40" diffuse="0.68 0.68 0.68" specular="0.25 0.25 0.25"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.14 0.17 0.22" rgb2="0.06 0.08 0.11" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker"
             rgb1="0.88 0.90 0.92" rgb2="0.80 0.83 0.86" width="256" height="256"/>
    <material name="floor_mat" texture="grid" texrepeat="12 12" texuniform="true" reflectance="0.08"/>
    <material name="steel_mat" rgba="0.34 0.38 0.44 1" specular="0.55" shininess="0.5"/>
    <material name="frame_mat" rgba="0.17 0.19 0.23 1"/>
    <material name="tick_mat" rgba="0.82 0.86 0.92 0.9"/>
  </asset>

  <worldbody>
    <camera name="tile_cam" pos="0.03 -0.92 0.34" xyaxes="1 0 0 0 0.16 0.99"/>
    <light pos="-0.6 -1.1 1.8" dir="0.25 0.45 -1" diffuse="0.78 0.78 0.78" castshadow="true"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor_mat" friction="1.0 0.005 0.0001"/>

    <!-- Background height gauge (0.05, 0.10, 0.20, 0.30, 0.40, 0.50 m) -->
    <body name="gauge" pos="0.03 0.15 0.28">
      <geom type="box" size="0.32 0.006 0.28" material="frame_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.008 -0.23" size="0.30 0.002 0.002" material="tick_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.008 -0.18" size="0.30 0.002 0.002" material="tick_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.008 -0.08" size="0.30 0.002 0.002" material="tick_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.008  0.02" size="0.30 0.002 0.002" material="tick_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.008  0.12" size="0.30 0.002 0.002" material="tick_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 -0.008  0.22" size="0.30 0.002 0.002" material="tick_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Compliant leg: drops 0.27 m while passive X-spring drives realistic heel-strike + scuff -->
    <body name="hip" pos="-0.09 0 0.68">
      <joint name="hip_x" type="slide" axis="1 0 0" stiffness="75" springref="0.26" damping="1.6"/>
      <joint name="hip_z" type="slide" axis="0 0 1" damping="0.1"/>
      <geom type="box" size="0.055 0.042 0.035" mass="7.2" material="steel_mat" contype="0" conaffinity="0"/>
      <body name="thigh" pos="0 0 0">
        <joint name="hip_pitch" type="hinge" axis="0 1 0" stiffness="58" damping="2.6" limited="true" range="-48 25"/>
        <geom type="capsule" fromto="0 0 0 0.095 0 -0.195" size="0.019" mass="0.8" material="steel_mat" contype="0" conaffinity="0"/>
        <body name="shin" pos="0.095 0 -0.195">
          <joint name="knee_pitch" type="hinge" axis="0 1 0" stiffness="58" damping="2.6" limited="true" range="-25 60"/>
          <geom type="capsule" fromto="0 0 0 -0.095 0 -0.195" size="0.016" mass="0.5" material="frame_mat" contype="0" conaffinity="0"/>
          <body name="foot" pos="-0.095 0 -0.195">
            <joint name="ankle_pitch" type="hinge" axis="0 1 0" stiffness="22" damping="1.0" limited="true" range="-30 30"/>
            <geom name="tpu_sole" type="box" pos="0 0 -0.018" size="0.055 0.032 0.018" mass="0.4"
                  rgba="0.18 0.74 0.46 1" friction="0.65 0.005 0.0001"
                  tpushore="{shore_a:.2f}" tpucompset="0.28" tputhickness="0.036"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def shore_to_rgba(shore: float) -> np.ndarray:
    """Smooth perceptually clear gradient: 35A (cyan) -> 66A (green) -> 98A (amber-orange)."""
    u = float(np.clip((shore - 35.0) / (98.0 - 35.0), 0.0, 1.0))
    c0 = np.array([0.14, 0.72, 0.92], dtype=np.float32)
    c1 = np.array([0.18, 0.78, 0.44], dtype=np.float32)
    c2 = np.array([0.96, 0.52, 0.12], dtype=np.float32)
    rgb = (1.0 - 2.0 * u) * c0 + (2.0 * u) * c1 if u < 0.5 else (2.0 - 2.0 * u) * c1 + (2.0 * u - 1.0) * c2
    return np.array([rgb[0], rgb[1], rgb[2], 1.0], dtype=np.float32)


def draw_text(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: int = 2) -> None:
    """Blit crisp bitmap text onto an RGB uint8 image."""
    h, w, _ = img.shape
    cx = x
    for ch in text.upper():
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for row_idx, row in enumerate(glyph):
            py0 = y + row_idx * scale
            py1 = min(py0 + scale, h)
            if py0 < 0 or py0 >= h:
                continue
            for col_idx, bit in enumerate(row):
                if bit == "1":
                    px0 = cx + col_idx * scale
                    px1 = min(px0 + scale, w)
                    if 0 <= px0 < w:
                        img[py0:py1, px0:px1] = color
        cx += 6 * scale


def annotate_tile(
    tile: np.ndarray,
    shore: float,
    rgba: np.ndarray,
    mu_ratio: float,
    stress_mpa: float,
) -> np.ndarray:
    """Add compact dark HUD strip at top of each tile: Shore label + muB & stress bars."""
    out = tile.copy()
    h, w, _ = out.shape
    bar_h = 22
    out[:bar_h, :, :] = (out[:bar_h, :, :].astype(np.float32) * 0.25 + 16.0).astype(np.uint8)

    swatch_rgb = tuple(int(np.clip(c * 255.0, 0, 255)) for c in rgba[:3])
    out[4:bar_h - 4, 5:11] = swatch_rgb
    draw_text(out, f"{shore:2.0f}A", x=16, y=4, color=(240, 244, 248), scale=2)

    # Right side: two mini telemetry bars (top = residual muB/muBi, bottom = normalized stress)
    bx0 = w - 82
    bx1 = w - 6
    bw = bx1 - bx0
    if bw > 20:
        # muB / muBi bar (green-cyan)
        out[4:10, bx0:bx1] = (42, 48, 56)
        fill_mu = int(round(np.clip(mu_ratio, 0.0, 1.0) * bw))
        if fill_mu > 0:
            out[4:10, bx0:bx0 + fill_mu] = swatch_rgb

        # Stress bar (amber-red, full scale = 0.6 MPa)
        out[12:18, bx0:bx1] = (42, 48, 56)
        fill_st = int(round(np.clip(stress_mpa / 0.60, 0.0, 1.0) * bw))
        if fill_st > 0:
            out[12:18, bx0:bx0 + fill_st] = (242, 118, 68)
    return out


def start_ffmpeg(out_path: pathlib.Path, width: int, height: int, fps: int) -> subprocess.Popen:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found. Install it via: sudo apt install -y ffmpeg")

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
    ]
    if out_path.suffix.lower() == ".webp":
        cmd += [
            "-vcodec", "libwebp", "-lossless", "0",
            "-compression_level", "5", "-q:v", "78",
            "-loop", "0", "-preset", "default", "-an",
        ]
    else:
        cmd += [
            "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "20", "-movflags", "+faststart", "-an",
        ]
    cmd.append(str(out_path))
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main() -> None:
    parser = argparse.ArgumentParser(description="VeltoSim Warp 4x4 GPU Shore A DR Recorder")
    parser.add_argument("--outdir", default="/tmp/veltosim_warp_media")
    parser.add_argument("--format", choices=["webp", "mp4", "both"], default="both")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--duration", type=float, default=3.2, help="Clip duration in seconds")
    parser.add_argument("--fps", type=int, choices=[25, 50], default=25)
    parser.add_argument("--tile-w", type=int, default=240)
    parser.add_argument("--tile-h", type=int, default=160)
    args = parser.parse_args()

    nworld = 16
    rows, cols = 4, 4
    shores = np.linspace(35.0, 98.0, nworld)
    rgbas = [shore_to_rgba(float(s)) for s in shores]

    # 1. Compile all 16 Shore A compounds through VeltoSim CPU C++ mj_setConst
    m_cpu = mujoco.MjModel.from_xml_string(make_leg_xml(70.0))
    sole_id = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "tpu_sole")
    assert sole_id >= 0, "tpu_sole geom not found"

    tpu_stack = []
    for s in shores:
        m_tmp = mujoco.MjModel.from_xml_string(make_leg_xml(float(s)))
        tpu_stack.append(m_tmp.geom_tpu.copy())
    tpu_batch = np.stack(tpu_stack, axis=0)  # (16, ngeom, 20)
    mu_bi_all = np.maximum(tpu_batch[:, sole_id, 7], 1e-12)

    # 2. Upload batched geom_tpu to GPU and capture 50 Hz RL step (10 x 2 ms) in a CUDA Graph
    wp.init()
    with wp.ScopedDevice(args.device):
        m_wp = mjw.put_model(m_cpu, batch_sizes={"geom_tpu": nworld})
        target_dtype = m_wp.geom_tpu.numpy().dtype
        m_wp.geom_tpu.assign(tpu_batch.astype(target_dtype))

        d_wp = mjw.make_data(m_cpu, nworld=nworld, nconmax=24, njmax=96)
        mjw.reset_data(m_wp, d_wp)

        # Warm up kernel compilation prior to CUDA Graph capture
        mjw.step(m_wp, d_wp)
        mjw.reset_data(m_wp, d_wp)
        wp.synchronize()

        with wp.ScopedCapture() as capture:
            for _ in range(10):  # 10 x 2.0 ms = 20 ms (50 Hz RL step)
                mjw.step(m_wp, d_wp)
        step_graph = capture.graph

        # 3. Pre-simulate all frames on GPU via CUDA Graph and record trajectories
        launches_per_frame = 50 // args.fps  # 2 for 25 fps, 1 for 50 fps
        nframes = int(round(args.duration * args.fps))

        qpos_frames = np.zeros((nframes, nworld, m_cpu.nq), dtype=np.float64)
        tpustate_frames = np.zeros((nframes, nworld, 7), dtype=np.float32)

        t0 = time.perf_counter()
        for fi in range(nframes):
            qpos_frames[fi] = d_wp.qpos.numpy()
            tpustate_frames[fi] = d_wp.geom_tpustate.numpy()[:, sole_id, :]
            for _ in range(launches_per_frame):
                wp.capture_launch(step_graph)
            wp.synchronize()
        elapsed = time.perf_counter() - t0

        total_phys_steps = nframes * launches_per_frame * 10 * nworld
        overflow = int(np.max(d_wp.overflow.numpy())) if hasattr(d_wp, "overflow") else 0

    print(
        f"[gpu] Simulated {nworld} worlds x {args.duration:.2f}s via CUDA Graph in {elapsed:.3f}s "
        f"({total_phys_steps / max(elapsed, 1e-6):,.0f} phys steps/s, overflow={overflow})"
    )

    # Print summary table across the 16 Shore A worlds
    print("-" * 82)
    print(f"{'World':>5} {'Shore':>6} {'MinHipZ[m]':>11} {'PeakStress[kPa]':>16} {'muB/muBi':>10} {'Wear[mm^3]':>12} {'Clip':>6}")
    print("-" * 82)
    for w in range(nworld):
        min_z = float(np.min(0.68 + qpos_frames[:, w, 1]))
        peak_kpa = float(np.max(tpustate_frames[:, w, 5]) * 1e-3)
        mu_rat = float(tpustate_frames[-1, w, 0] / mu_bi_all[w])
        wear_mm3 = float(tpustate_frames[-1, w, 4] * 1e9)
        clip = float(np.max(tpustate_frames[:, w, 6]))
        print(f"{w:5d} {shores[w]:5.0f}A {min_z:11.4f} {peak_kpa:16.1f} {mu_rat:10.4f} {wear_mm3:12.4e} {clip:6.2f}")

    # 4. Render 4x4 grid offscreen with MuJoCo Renderer and encode via ffmpeg
    pad = 2
    header_h = 30
    grid_w = cols * args.tile_w + (cols - 1) * pad
    grid_h = header_h + rows * args.tile_h + (rows - 1) * pad
    # Ensure even dimensions for yuv420p H.264
    grid_w += grid_w % 2
    grid_h += grid_h % 2

    m_vis = mujoco.MjModel.from_xml_string(make_leg_xml(70.0))
    m_vis.vis.global_.offwidth = max(m_vis.vis.global_.offwidth, args.tile_w)
    m_vis.vis.global_.offheight = max(m_vis.vis.global_.offheight, args.tile_h)
    d_vis = mujoco.MjData(m_vis)
    renderer = mujoco.Renderer(m_vis, height=args.tile_h, width=args.tile_w)

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    exts = ["webp", "mp4"] if args.format == "both" else [args.format]
    out_paths = [outdir / f"veltosim_warp_dr_4x4.{ext}" for ext in exts]
    procs = [start_ffmpeg(p, grid_w, grid_h, args.fps) for p in out_paths]

    try:
        for fi in range(nframes):
            canvas = np.full((grid_h, grid_w, 3), 22, dtype=np.uint8)
            sim_t = fi / args.fps
            draw_text(
                canvas,
                f"VELTOSIM WARP  16X GPU SHORE A DR 35A-98A  CUDA GRAPH  T={sim_t:4.2f}S",
                x=10,
                y=8,
                color=(226, 232, 240),
                scale=2,
            )

            for w in range(nworld):
                r, c = divmod(w, cols)
                m_vis.geom_rgba[sole_id] = rgbas[w]
                d_vis.qpos[:] = qpos_frames[fi, w]
                mujoco.mj_kinematics(m_vis, d_vis)

                renderer.update_scene(d_vis, camera="tile_cam")
                tile = renderer.render()
                st = tpustate_frames[fi, w]
                tile = annotate_tile(
                    tile,
                    shore=float(shores[w]),
                    rgba=rgbas[w],
                    mu_ratio=float(st[0] / mu_bi_all[w]),
                    stress_mpa=float(st[5] * 1e-6),
                )

                y0 = header_h + r * (args.tile_h + pad)
                x0 = c * (args.tile_w + pad)
                canvas[y0:y0 + args.tile_h, x0:x0 + args.tile_w] = tile

            raw = canvas.tobytes()
            for proc in procs:
                assert proc.stdin is not None
                proc.stdin.write(raw)
    finally:
        renderer.close()
        for proc, p in zip(procs, out_paths):
            if proc.stdin is not None:
                proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg exited with code {ret} for {p}")
            print(f"[ok] {p} ({grid_w}x{grid_h} @ {args.fps} fps) -> {p.stat().st_size / 1024.0:.0f} KB")


if __name__ == "__main__":
    main()
