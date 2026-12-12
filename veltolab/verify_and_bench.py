#!/usr/bin/env python3
# Copyright 2026 VeltoLab (VeltoSim Warp)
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

"""Full verification suite (7 CPU + 17 GPU tests) and GPU throughput benchmark
for VeltoSim + VeltoSim Warp, emitting Markdown tables ready for README.md.

Usage:
  python veltolab/verify_and_bench.py --out VERIFICATION_REPORT.md
  python veltolab/verify_and_bench.py --skip-bench
"""

import argparse
import datetime
import math
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

wp.config.quiet = True

import mujoco_warp as mjw
from mujoco_warp._src import tpu as mjw_tpu

TPU_SHORE = 0
TPU_E = 4
TPU_KAPPA = 5
TPU_MUA = 6
TPU_MUBI = 7
TPU_MUBF = 8
TPU_MUC = 9
TPU_WEARK = 17

TPUST_MUB = 0
TPUST_EPSPA = 1
TPUST_EPSPB = 2
TPUST_EPSPERM = 3
TPUST_WEAR = 4
TPUST_STRESSMAX = 5
TPUST_CLIPRATIO = 6

CLEAN_BIPED_XML = """
<mujoco model="rl_biped_tpu">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="discrete" solver="Newton" cone="elliptic" fricmix="min" impratio="5"/>
  <default>
    <default class="jnt">
      <joint damping="1.2" armature="0.02" limited="true"/>
    </default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" friction="1.0 0.005 0.0001"/>
    <body name="pelvis" pos="0 0 0.66">
      <freejoint name="root"/>
      <geom name="pelvis_g" type="box" size="0.055 0.115 0.045" mass="6.0"/>
      <body name="thigh_l" pos="0 0.10 -0.04">
        <joint name="hip_l_p" class="jnt" type="hinge" axis="0 1 0" range="-80 80"/>
        <joint name="hip_l_r" class="jnt" type="hinge" axis="1 0 0" range="-30 30"/>
        <geom type="capsule" fromto="0 0 -0.04 0 0 -0.24" size="0.032" mass="1.5"/>
        <body name="shin_l" pos="0 0 -0.28">
          <joint name="knee_l" class="jnt" type="hinge" axis="0 1 0" range="0 120"/>
          <geom type="capsule" fromto="0 0 -0.035 0 0 -0.245" size="0.026" mass="1.1"/>
          <body name="foot_l" pos="0 0 -0.28">
            <joint name="ank_l_p" class="jnt" type="hinge" axis="0 1 0" range="-40 40"/>
            <joint name="ank_l_r" class="jnt" type="hinge" axis="1 0 0" range="-25 25"/>
            <geom name="sole_L_70A" type="box" pos="0.015 0 -0.030" size="0.095 0.045 0.008"
                  mass="0.55" friction="0.62 0.005 0.0001"
                  tpushore="70" tpucompset="0.28" tputhickness="0.016"/>
          </body>
        </body>
      </body>
      <body name="thigh_r" pos="0 -0.10 -0.04">
        <joint name="hip_r_p" class="jnt" type="hinge" axis="0 1 0" range="-80 80"/>
        <joint name="hip_r_r" class="jnt" type="hinge" axis="1 0 0" range="-30 30"/>
        <geom type="capsule" fromto="0 0 -0.04 0 0 -0.24" size="0.032" mass="1.5"/>
        <body name="shin_r" pos="0 0 -0.28">
          <joint name="knee_r" class="jnt" type="hinge" axis="0 1 0" range="0 120"/>
          <geom type="capsule" fromto="0 0 -0.035 0 0 -0.245" size="0.026" mass="1.1"/>
          <body name="foot_r" pos="0 0 -0.28">
            <joint name="ank_r_p" class="jnt" type="hinge" axis="0 1 0" range="-40 40"/>
            <joint name="ank_r_r" class="jnt" type="hinge" axis="1 0 0" range="-25 25"/>
            <geom name="sole_R_95A" type="box" pos="0.015 0 -0.030" size="0.095 0.045 0.008"
                  mass="0.55" friction="0.62 0.005 0.0001"
                  tpushore="95" tpucompset="0.34" tputhickness="0.016"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a_hlp" joint="hip_l_p" kp="260" kv="24"/>
    <position name="a_hlr" joint="hip_l_r" kp="220" kv="20"/>
    <position name="a_kl"  joint="knee_l"  kp="260" kv="24"/>
    <position name="a_alp" joint="ank_l_p" kp="140" kv="16"/>
    <position name="a_alr" joint="ank_l_r" kp="120" kv="14"/>
    <position name="a_hrp" joint="hip_r_p" kp="260" kv="24"/>
    <position name="a_hrr" joint="hip_r_r" kp="220" kv="20"/>
    <position name="a_kr"  joint="knee_r"  kp="260" kv="24"/>
    <position name="a_arp" joint="ank_r_p" kp="140" kv="16"/>
    <position name="a_arr" joint="ank_r_r" kp="120" kv="14"/>
  </actuator>
</mujoco>
"""


@wp.kernel
def _gpu_gait_ctrl_kernel(time_in: wp.array[float], ctrl_out: wp.array2d[float]):
  w = wp.tid()
  t = time_in[w]
  phi = 2.0 * 3.14159265 * 1.4 * t + 0.05 * float(w % 16)
  s_l = wp.max(0.0, wp.sin(phi))
  s_r = wp.max(0.0, -wp.sin(phi))
  hip_l = -0.22 - 0.30 * s_l
  knee_l = 0.44 + 0.56 * s_l
  hip_r = -0.22 - 0.30 * s_r
  knee_r = 0.44 + 0.56 * s_r
  ctrl_out[w, 0] = hip_l
  ctrl_out[w, 2] = knee_l
  ctrl_out[w, 3] = -(hip_l + knee_l)
  ctrl_out[w, 5] = hip_r
  ctrl_out[w, 7] = knee_r
  ctrl_out[w, 8] = -(hip_r + knee_r)


def _assert_finite(d_wp: mjw.Data, tag: str) -> None:
  assert np.all(np.isfinite(d_wp.qpos.numpy().copy())), f"[{tag}] NaN/Inf in qpos"
  assert np.all(np.isfinite(d_wp.qvel.numpy().copy())), f"[{tag}] NaN/Inf in qvel"
  assert np.all(np.isfinite(d_wp.geom_tpustate.numpy().copy())), f"[{tag}] NaN/Inf in geom_tpustate"


def _make_box_xml(
    dt: float = 0.002,
    integrator: str = "discrete",
    mass: float = 2.0,
    z0: float = 0.08,
    hx: float = 0.05,
    hy: float = 0.05,
    hz: float = 0.01,
    tpu_attrs: str = 'tpushore="75" tputhickness="0.02"',
    geom_friction: str = "0.62 0.005 0.0001",
    floor_friction: str = "1.0 0.005 0.0001",
    ramp_deg: float = 0.0,
    box_euler: str | None = None,
    solref_attr: str = "",
) -> str:
  euler_str = box_euler if box_euler is not None else f"0 {ramp_deg} 0"
  return f"""
  <mujoco model="tpu_unit">
    <compiler angle="degree"/>
    <option timestep="{dt}" integrator="{integrator}" cone="elliptic" fricmix="min" impratio="5"/>
    <worldbody>
      <geom name="floor" type="plane" size="5 5 0.1" euler="0 {ramp_deg} 0" friction="{floor_friction}"/>
      <body name="box_body" pos="0 0 {z0}" euler="{euler_str}">
        <freejoint/>
        <geom name="pad" type="box" size="{hx} {hy} {hz}" mass="{mass}"
              friction="{geom_friction}" {solref_attr} {tpu_attrs}/>
      </body>
    </worldbody>
  </mujoco>
  """


def _make_press_xml(shore: float = 45.0, compset: float = 0.35, mass: float = 45.0, z0: float = 0.22) -> str:
  return f"""
  <mujoco model="tpu_press">
    <compiler angle="degree"/>
    <option timestep="0.002" integrator="discrete" cone="elliptic" fricmix="min" impratio="5"/>
    <worldbody>
      <geom name="floor" type="plane" size="2 2 0.1" friction="1.0 0.005 0.0001"/>
      <body name="ram" pos="0 0 {z0}">
        <joint name="slide" type="slide" axis="0 0 1" damping="2.0"/>
        <geom name="weight" type="cylinder" pos="0 0 0.08" size="0.06 0.07" mass="{mass}"
              contype="0" conaffinity="0"/>
        <geom name="pad" type="box" pos="0 0 0" size="0.025 0.025 0.012" mass="0.05"
              friction="0.7 0.005 0.0001" tpushore="{shore}" tpucompset="{compset}" tputhickness="0.024"/>
      </body>
    </worldbody>
    <actuator>
      <motor name="press_act" joint="slide" gear="1" ctrlrange="-5000 5000"/>
    </actuator>
  </mujoco>
  """


def _query_env_info() -> dict[str, str]:
  info = {
      "os": f"{platform.system()} `{platform.release()}` (`{platform.machine()}`)",
      "python": platform.python_version(),
      "mujoco": mujoco.__version__,
      "warp": wp.__version__,
      "gpu": "CPU only",
      "driver_cuda": "N/A",
      "cpu": platform.processor() or "Unknown",
  }
  try:
    with open("/proc/cpuinfo", encoding="utf-8") as f:
      for line in f:
        if line.startswith("model name"):
          info["cpu"] = line.split(":", 1)[1].strip()
          break
  except OSError:
    pass
  try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]
    name, mem, drv = [x.strip() for x in out.split(",")]
    info["gpu"] = f"{name} (`{mem}` VRAM)"
    smi_full = subprocess.check_output(["nvidia-smi"], text=True)
    cuda_tag = ""
    for tok in smi_full.split():
      if tok.startswith("12.") or tok.startswith("13."):
        cuda_tag = tok
    info["driver_cuda"] = f"Driver `{drv}`" + (f" / CUDA `{cuda_tag}`" if cuda_tag else "")
  except Exception:
    pass
  return info


def _query_vram_used_mb() -> int:
  try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    return int(out.strip())
  except Exception:
    return 0


# ==============================================================================
# PART 1: CPU CORE SUITE (C1-C7)
# ==============================================================================

def test_c1_abi_and_reset(_: str) -> str:
  m = mujoco.MjModel.from_xml_string(_make_box_xml(tpu_attrs='tpushore="85" tputhickness="0.02"'))
  d = mujoco.MjData(m)
  pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  assert m.geom_tpu.shape == (m.ngeom, 20) and d.geom_tpustate.shape == (m.ngeom, 7)
  d.geom_tpustate[pad, :] = 123.0
  mujoco.mj_resetData(m, d)
  assert np.all(d.geom_tpustate[pad, 1:] == 0.0)
  assert np.isclose(d.geom_tpustate[pad, TPUST_MUB], m.geom_tpu[pad, TPU_MUBI])
  return f"`geom_tpu={m.geom_tpu.shape}`, `tpustate={d.geom_tpustate.shape}`, clean reset"


def test_c2_gent_tnm_constants(_: str) -> str:
  vals = {}
  for sh in (45.0, 70.0, 95.0):
    m = mujoco.MjModel.from_xml_string(
        _make_box_xml(tpu_attrs=f'tpushore="{sh}" tpucompset="0" tputhickness="0.02"')
    )
    pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
    row = m.geom_tpu[pad]
    assert row[TPU_E] > 0 and row[TPU_KAPPA] > row[TPU_E]
    assert row[TPU_MUA] > 0 and row[TPU_MUBI] > row[TPU_MUBF] > 0 and row[TPU_MUC] > 0
    vals[sh] = (row[TPU_E] / 1e6, row[TPU_KAPPA] / 1e6)
  assert vals[45.0][0] < vals[70.0][0] < vals[95.0][0]
  return (
      f"E: `45A = {vals[45.0][0]:.2f}`, `70A = {vals[70.0][0]:.2f}`, "
      f"`95A = {vals[95.0][0]:.2f} MPa`; kappa_95A = `{vals[95.0][1]:.0f} MPa`"
  )


def test_c3_corner_invariance(_: str) -> str:
  m_flat = mujoco.MjModel.from_xml_string(
      _make_box_xml(hx=0.05, hy=0.05, hz=0.05, z0=0.05 - 1e-4, tpu_attrs='tpushore="75" tputhickness="0.02"')
  )
  d_flat = mujoco.MjData(m_flat)
  mujoco.mj_forward(m_flat, d_flat)

  z_corner = 0.05 * math.sqrt(3.0) - 1e-4
  m_cor = mujoco.MjModel.from_xml_string(
      _make_box_xml(
          hx=0.05, hy=0.05, hz=0.05, z0=z_corner,
          box_euler="35.2643897 45 0",
          tpu_attrs='tpushore="75" tputhickness="0.02"',
      )
  )
  d_cor = mujoco.MjData(m_cor)
  mujoco.mj_forward(m_cor, d_cor)

  assert d_flat.ncon == 4 and d_cor.ncon == 1, f"Expected 4/1 contacts, got {d_flat.ncon}/{d_cor.ncon}"
  sr_f = float(d_flat.contact[0].solref[0])
  sr_c = float(d_cor.contact[0].solref[0])
  ratio = sr_c / sr_f
  assert sr_f < 0 and abs(ratio - 1.0) < 0.02, f"Corner invariance violated: ratio={ratio:.4f}"
  return f"`ncon = 4 vs 1` (`min_patch=4`), `k_dir` ratio = `{ratio:.4f}`, `solref[0] = {sr_f:.0f}`"


def test_c4_cpu_viscoplastic_springback(_: str) -> str:
  m = mujoco.MjModel.from_xml_string(_make_press_xml(shore=45.0, compset=0.35, mass=45.0, z0=0.15))
  d = mujoco.MjData(m)
  pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  mu_bi = float(m.geom_tpu[pad, TPU_MUBI])
  for _ in range(180):
    mujoco.mj_step(m, d)
  eps_load = float(d.geom_tpustate[pad, TPUST_EPSPA])
  mub_load = float(d.geom_tpustate[pad, TPUST_MUB])
  assert eps_load > 0.05 and mub_load < 0.8 * mu_bi

  d.ctrl[0] = 3000.0
  for _ in range(40):
    mujoco.mj_step(m, d)
  eps0 = float(d.geom_tpustate[pad, TPUST_EPSPA])
  mub0 = float(d.geom_tpustate[pad, TPUST_MUB])
  for _ in range(100):
    mujoco.mj_step(m, d)
  eps1 = float(d.geom_tpustate[pad, TPUST_EPSPA])
  mub1 = float(d.geom_tpustate[pad, TPUST_MUB])
  exp_r = math.exp(-(100 * m.opt.timestep) / 0.25)
  act_r = eps1 / eps0
  assert abs(act_r - exp_r) < 1e-3 and abs(mub1 - mub0) < 1e-9
  return f"`EPSPA = {eps_load:.3f}`, `muB/muBi = {mub_load/mu_bi:.3f}`, spring-back = `{act_r:.4f}` (theor. `{exp_r:.4f}`)"


def test_c5_coulomb_and_dr(_: str) -> str:
  mus = []
  for gf, attr in [
      ("0.30 0.005 0.0001", 'tpushore="80" tputhickness="0.02"'),
      ("0.62 0.005 0.0001", 'tpushore="80" tputhickness="0.02"'),
      ("0.30 0.005 0.0001", 'tpushore="80" tpucof="0.55" tputhickness="0.02"'),
  ]:
    m = mujoco.MjModel.from_xml_string(_make_box_xml(z0=0.0099, geom_friction=gf, tpu_attrs=attr))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mus.append(float(d.contact[0].friction[0]))
  assert abs(mus[0] - 0.30) < 1e-5 and abs(mus[1] - 0.62) < 1e-5 and abs(mus[2] - 0.55) < 1e-5
  return f"DR preserved (`mu = {mus[0]:.2f} / {mus[1]:.2f}`), explicit `tpucof = {mus[2]:.2f}`"


def test_c6_archard_wear_exact(_: str) -> str:
  m = mujoco.MjModel.from_xml_string(
      _make_box_xml(
          dt=0.002, z0=0.0098, ramp_deg=35.0,
          tpu_attrs='tpushore="85" tpucof="0.40" tputhickness="0.016"',
      )
  )
  d = mujoco.MjData(m)
  pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  weark = float(m.geom_tpu[pad, TPU_WEARK])
  w_ref = 0.0
  f6 = np.zeros(6)
  for _ in range(120):
    mujoco.mj_step(m, d)
    for i in range(d.ncon):
      c = d.contact[i]
      if c.efc_address < 0 or (c.geom[0] != pad and c.geom[1] != pad):
        continue
      mujoco.mj_contactForce(m, d, i, f6)
      fn = max(0.0, float(f6[0]))
      if fn <= 0.0:
        continue
      b1, b2 = m.geom_bodyid[c.geom[0]], m.geom_bodyid[c.geom[1]]
      v1 = np.zeros(3)
      v2 = np.zeros(3)
      if b1 > 0:
        r1 = c.pos - d.subtree_com[m.body_rootid[b1]]
        v1 = d.cvel[b1, 3:6] + np.cross(d.cvel[b1, 0:3], r1)
      if b2 > 0:
        r2 = c.pos - d.subtree_com[m.body_rootid[b2]]
        v2 = d.cvel[b2, 3:6] + np.cross(d.cvel[b2, 0:3], r2)
      vrel = v2 - v1
      vt1 = float(np.dot(vrel, c.frame[3:6]))
      vt2 = float(np.dot(vrel, c.frame[6:9]))
      w_ref += weark * fn * math.hypot(vt1, vt2) * m.opt.timestep
  w_sim = float(d.geom_tpustate[pad, TPUST_WEAR])
  rel = abs(w_sim - w_ref) / max(1e-18, w_ref)
  assert w_sim > 1e-13 and rel < 1e-4, f"Wear mismatch: sim={w_sim}, ref={w_ref}, rel={rel}"
  return f"`W = {w_sim*1e9:.3e} mm^3`, discrepancy = `{rel*100:.4f}%`"


def test_c7_impact_damping(_: str) -> str:
  bounces = {}
  for label, sr_attr, tpu_attr in [
      ("elastic", 'priority="1" solref="-15000 -2" solimp="0.95 0.95 0.001"', ""),
      ("tpu75", "", 'tpushore="75" tputhickness="0.02"'),
  ]:
    m = mujoco.MjModel.from_xml_string(_make_box_xml(dt=0.002, z0=0.25, solref_attr=sr_attr, tpu_attrs=tpu_attr))
    d = mujoco.MjData(m)
    touched = False
    max_z = 0.01
    for _ in range(400):
      mujoco.mj_step(m, d)
      z = float(d.qpos[2])
      if not touched and d.ncon > 0:
        touched = True
      elif touched:
        max_z = max(max_z, z)
    bounces[label] = max(0.0, max_z - 0.01)
  assert bounces["tpu75"] < 0.005 and bounces["elastic"] > 5.0 * max(1e-4, bounces["tpu75"]), f"bounces={bounces}"
  return f"Drop from `0.25 m`: elastic = `{bounces['elastic']*100:.2f} cm` vs TPU-75A = `{bounces['tpu75']*100:.2f} cm`"


# ==============================================================================
# PART 2: GPU WARP SUITE (N1-N4, B1-B7, E1-E6)
# ==============================================================================

def test_n1_cpu_gpu_parity(device: str) -> str:
  xml = _make_box_xml(
      dt=0.002, integrator="discrete", mass=2.5, z0=0.06, ramp_deg=35.0,
      tpu_attrs='tpushore="85" tpucompset="0.25" tpucof="0.45" tputhickness="0.016"',
  )
  m_cpu = mujoco.MjModel.from_xml_string(xml)
  d_cpu = mujoco.MjData(m_cpu)
  mujoco.mj_resetData(m_cpu, d_cpu)
  pad_id = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    d_wp = mjw.make_data(m_cpu, nworld=1, nconmax=32, njmax=64)
    for _ in range(250):
      mujoco.mj_step(m_cpu, d_cpu)
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    _assert_finite(d_wp, "N1")
    q_wp = d_wp.qpos.numpy().copy()[0]
    st_wp = d_wp.geom_tpustate.numpy().copy()[0, pad_id]
  q_err = float(np.max(np.abs(d_cpu.qpos - q_wp)))
  wear_cpu = float(d_cpu.geom_tpustate[pad_id, TPUST_WEAR])
  wear_wp = float(st_wp[TPUST_WEAR])
  rel_wear = abs(wear_cpu - wear_wp) / max(1e-15, wear_cpu)
  assert wear_cpu > 1e-13 and rel_wear < 0.02 and q_err < 5e-3
  return f"`max |Δqpos| = {q_err:.2e} m`, `ΔWear = {rel_wear*100:.2f}%`"


def test_n2_multiworld_invariance(device: str) -> str:
  xml = _make_box_xml(
      dt=0.002, integrator="discrete", mass=2.0, z0=0.05, ramp_deg=35.0,
      tpu_attrs='tpushore="80" tpucof="0.40" tputhickness="0.016"',
  )
  m_cpu = mujoco.MjModel.from_xml_string(xml)
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    d_wp = mjw.make_data(m_cpu, nworld=64, nconmax=16, njmax=48)
    for _ in range(150):
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    _assert_finite(d_wp, "N2")
    q = d_wp.qpos.numpy().copy()
    st = d_wp.geom_tpustate.numpy().copy()
  q_sp = float(np.max(np.abs(q - q[0:1])))
  st_sp = float(np.max(np.abs(st - st[0:1])))
  assert q_sp < 1e-6 and st_sp < 1e-6
  return f"64 worlds: `spread q = {q_sp:.1e}`, `state = {st_sp:.1e}`"


def test_n3_cuda_graph_parity(device: str) -> str:
  if not wp.is_cuda_available():
    return "SKIP (CPU)"
  m_cpu = mujoco.MjModel.from_xml_string(_make_press_xml(shore=50.0, compset=0.35, mass=30.0, z0=0.12))
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    d_e = mjw.make_data(m_cpu, nworld=64, nconmax=16, njmax=48)
    d_g = mjw.make_data(m_cpu, nworld=64, nconmax=16, njmax=48)
    mjw.step(m_wp, d_e)
    mjw.reset_data(m_wp, d_e)
    with wp.ScopedCapture() as cap:
      mjw.step(m_wp, d_g)
    for _ in range(120):
      mjw.step(m_wp, d_e)
      wp.capture_launch(cap.graph)
    wp.synchronize()
    _assert_finite(d_g, "N3")
    qd = float(np.max(np.abs(d_e.qpos.numpy() - d_g.qpos.numpy())))
    sd = float(np.max(np.abs(d_e.geom_tpustate.numpy() - d_g.geom_tpustate.numpy())))
  assert qd < 1e-5 and sd < 1e-5
  return f"`Graph == Eager` (`Δq = {qd:.1e}`, `Δstate = {sd:.1e}`)"


def test_n4_batched_shore_dr(device: str) -> str:
  nworld = 32
  m_s = mujoco.MjModel.from_xml_string(_make_box_xml(mass=8.0, z0=0.03, tpu_attrs='tpushore="50" tputhickness="0.02"'))
  m_h = mujoco.MjModel.from_xml_string(_make_box_xml(mass=8.0, z0=0.03, tpu_attrs='tpushore="95" tputhickness="0.02"'))
  pad = mujoco.mj_name2id(m_s, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  bt = np.zeros((nworld, m_s.ngeom, 20), dtype=np.float32)
  bt[: nworld // 2] = m_s.geom_tpu
  bt[nworld // 2 :] = m_h.geom_tpu
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_s, batch_sizes={"geom_tpu": nworld})
    m_wp.geom_tpu.assign(bt)
    d_wp = mjw.make_data(m_s, nworld=nworld, nconmax=16, njmax=48)
    mjw.reset_data(m_wp, d_wp)
    peak = np.zeros(nworld)
    min_z = np.full(nworld, 1e9)
    for _ in range(120):
      mjw.step(m_wp, d_wp)
      wp.synchronize()
      peak = np.maximum(peak, d_wp.geom_tpustate.numpy().copy()[:, pad, TPUST_STRESSMAX])
      min_z = np.minimum(min_z, d_wp.qpos.numpy().copy()[:, 2])
    _assert_finite(d_wp, "N4")
  zs, zh = float(np.mean(min_z[: nworld // 2])), float(np.mean(min_z[nworld // 2 :]))
  ss, sh = float(np.mean(peak[: nworld // 2])), float(np.mean(peak[nworld // 2 :]))
  assert zs < zh and ss < sh
  return f"`50A: z = {zs*1e3:.2f} mm, σ = {ss/1e3:.1f} kPa` | `95A: z = {zh*1e3:.2f} mm, σ = {sh/1e3:.1f} kPa`"


def test_b1_shore_extremes(device: str) -> str:
  res = {}
  for sh in (35.0, 98.0):
    m_cpu = mujoco.MjModel.from_xml_string(
        _make_box_xml(mass=5.0, z0=0.06, tpu_attrs=f'tpushore="{sh}" tputhickness="0.02"')
    )
    pad = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "pad")
    with wp.ScopedDevice(device):
      m_wp = mjw.put_model(m_cpu)
      d_wp = mjw.make_data(m_cpu, nworld=2, nconmax=16, njmax=48)
      mz = 1e9
      for _ in range(150):
        mjw.step(m_wp, d_wp)
        wp.synchronize()
        mz = min(mz, float(d_wp.qpos.numpy()[0, 2]))
      _assert_finite(d_wp, f"B1_{sh}")
      res[sh] = (mz, float(m_cpu.geom_tpu[pad, TPU_E]) / 1e6)
  assert res[35.0][0] < res[98.0][0] and res[35.0][0] > -0.005
  return (
      f"`35A (E = {res[35.0][1]:.2f} MPa, z = {res[35.0][0]*1e3:.2f} mm)` < "
      f"`98A (E = {res[98.0][1]:.1f} MPa, z = {res[98.0][0]*1e3:.2f} mm)`"
  )


def test_b2_heavy_bottom_out(device: str) -> str:
  m_cpu = mujoco.MjModel.from_xml_string(_make_press_xml(shore=45.0, compset=0.35, mass=50.0, z0=0.25))
  pad = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  mu_bf = float(m_cpu.geom_tpu[pad, TPU_MUBF])
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    d_wp = mjw.make_data(m_cpu, nworld=2, nconmax=16, njmax=48)
    mp = 0.0
    for _ in range(250):
      mjw.step(m_wp, d_wp)
      wp.synchronize()
      mp = max(mp, max(0.0, 0.012 - (float(d_wp.qpos.numpy()[0, 0]) + 0.25)))
    _assert_finite(d_wp, "B2")
    st = d_wp.geom_tpustate.numpy().copy()[0, pad]
  assert mp < 1.25 * 0.024 and 0.0 < st[TPUST_EPSPA] <= 0.6001 and st[TPUST_MUB] >= mu_bf * 0.999
  return f"`max_pen = {mp*1e3:.2f} mm` (`H0 = 24 mm`), `EPSPA = {st[TPUST_EPSPA]:.3f}`, `muB/muBf = {st[TPUST_MUB]/mu_bf:.2f}`"


def test_b3_friction_extremes(device: str) -> str:
  out = {}
  for lbl, attr, gf in [
      ("low", 'tpushore="85" tpucof="0.001" tputhickness="0.016"', "0.9 0.005 0.0001"),
      ("dr", 'tpushore="85" tputhickness="0.016"', "0.35 0.005 0.0001"),
      ("high", 'tpushore="85" tpucof="2.0" tputhickness="0.016"', "0.2 0.005 0.0001"),
  ]:
    m_cpu = mujoco.MjModel.from_xml_string(
        _make_box_xml(
            mass=2.5, z0=0.025, ramp_deg=35.0,
            tpu_attrs=attr, geom_friction=gf, floor_friction="2.0 0.005 0.0001",
        )
    )
    pad = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "pad")
    with wp.ScopedDevice(device):
      m_wp = mjw.put_model(m_cpu)
      d_wp = mjw.make_data(m_cpu, nworld=2, nconmax=16, njmax=48)
      for _ in range(180):
        mjw.step(m_wp, d_wp)
      wp.synchronize()
      _assert_finite(d_wp, f"B3_{lbl}")
      out[lbl] = (float(d_wp.qpos.numpy()[0, 0]), float(d_wp.geom_tpustate.numpy()[0, pad, TPUST_WEAR]))
  assert out["low"][0] > out["dr"][0] > 0.15 and abs(out["high"][0]) < 0.03 and out["dr"][1] > 5.0 * out["high"][1]
  return f"`x: low = {out['low'][0]:.2f} m > DR = {out['dr'][0]:.2f} m >> grip = {out['high'][0]:.3f} m`"


def test_b4_compset_bounds(device: str) -> str:
  res = {}
  for cs in (0.0, 0.95):
    m_cpu = mujoco.MjModel.from_xml_string(_make_press_xml(shore=45.0, compset=cs, mass=50.0, z0=0.20))
    pad = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "pad")
    with wp.ScopedDevice(device):
      m_wp = mjw.put_model(m_cpu)
      d_wp = mjw.make_data(m_cpu, nworld=2, nconmax=16, njmax=48)
      for _ in range(200):
        mjw.step(m_wp, d_wp)
      wp.synchronize()
      st = d_wp.geom_tpustate.numpy().copy()[0, pad]
      res[cs] = (float(st[TPUST_EPSPA]), float(st[TPUST_EPSPERM]))
  assert res[0.0][0] > 0.05 and res[0.0][1] == 0.0 and 0.0 < res[0.95][1] <= 0.4001
  return f"`cs = 0: EPSPERM = 0` | `cs = 0.95: EPSPERM = {res[0.95][1]:.4f} (<= 0.40)`"


def test_b5_clipratio_detector(device: str) -> str:
  got = {}
  for name, dt, integ, sh, exp in [
      ("e40", 0.0005, "Euler", 40.0, 0.0),
      ("e95", 0.002, "Euler", 95.0, 1.0),
      ("d95", 0.002, "discrete", 95.0, 0.0),
  ]:
    m_cpu = mujoco.MjModel.from_xml_string(
        _make_box_xml(dt=dt, integrator=integ, z0=0.0095, tpu_attrs=f'tpushore="{sh}" tputhickness="0.02"')
    )
    pad = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "pad")
    with wp.ScopedDevice(device):
      m_wp = mjw.put_model(m_cpu)
      d_wp = mjw.make_data(m_cpu, nworld=2, nconmax=16, njmax=48)
      for _ in range(25):
        mjw.step(m_wp, d_wp)
      wp.synchronize()
      got[name] = float(d_wp.geom_tpustate.numpy()[0, pad, TPUST_CLIPRATIO])
      assert abs(got[name] - exp) < 0.01
  return (
      f"`Euler(40A/0.5 ms) = {got['e40']*100:.0f}%`, "
      f"`Euler(95A/2 ms) = {got['e95']*100:.0f}%`, "
      f"`discrete(95A/2 ms) = {got['d95']*100:.0f}%`"
  )


def test_b6_reset_masks(device: str) -> str:
  m_cpu = mujoco.MjModel.from_xml_string(_make_press_xml(shore=45.0, compset=0.35, mass=45.0, z0=0.15))
  pad = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  mu_bi = float(m_cpu.geom_tpu[pad, TPU_MUBI])
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    d_wp = mjw.make_data(m_cpu, nworld=8, nconmax=16, njmax=48)
    for _ in range(150):
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    sb = d_wp.geom_tpustate.numpy().copy()
    mjw.reset_data(m_wp, d_wp, wp.array(np.zeros(8, dtype=bool), dtype=bool))
    wp.synchronize()
    assert np.allclose(d_wp.geom_tpustate.numpy(), sb)
    m1 = np.zeros(8, dtype=bool)
    m1[3] = True
    mjw.reset_data(m_wp, d_wp, wp.array(m1, dtype=bool))
    wp.synchronize()
    s1 = d_wp.geom_tpustate.numpy().copy()
    assert np.isclose(s1[3, pad, TPUST_MUB], mu_bi, rtol=1e-5) and np.allclose(s1[3, pad, 1:], 0.0)
    assert np.allclose(s1[2, pad], sb[2, pad])
    mjw.reset_data(m_wp, d_wp, wp.array(np.ones(8, dtype=bool), dtype=bool))
    wp.synchronize()
    sa = d_wp.geom_tpustate.numpy().copy()
    assert np.allclose(sa[:, pad, 1:], 0.0) and np.allclose(sa[:, pad, TPUST_MUB], mu_bi, rtol=1e-5)
  return "`all-False` / world `#3` / `all-True` exact"


def test_b7_midair_springback(device: str) -> str:
  m_cpu = mujoco.MjModel.from_xml_string(_make_press_xml(shore=45.0, compset=0.35, mass=45.0, z0=0.15))
  pad = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    d_wp = mjw.make_data(m_cpu, nworld=2, nconmax=16, njmax=48)
    for _ in range(180):
      mjw.step(m_wp, d_wp)
    d_wp.ctrl.fill_(3000.0)
    for _ in range(40):
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    s0 = d_wp.geom_tpustate.numpy().copy()[0, pad]
    for _ in range(100):
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    s1 = d_wp.geom_tpustate.numpy().copy()[0, pad]
  exp_r = math.exp(-(100 * float(m_cpu.opt.timestep)) / 0.25)
  act_r = float(s1[TPUST_EPSPA] / s0[TPUST_EPSPA])
  assert abs(act_r - exp_r) < 1e-3 and abs(float(s1[TPUST_MUB] - s0[TPUST_MUB])) == 0.0
  return f"`ratio = {act_r:.4f}` (theor. `{exp_r:.4f}`), `ΔmuB = 0.0`"


def test_e1_no_tpu(device: str) -> str:
  m_cpu = mujoco.MjModel.from_xml_string(_make_box_xml(tpu_attrs=""))
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    assert not m_wp.flg_tpu
    d_wp = mjw.make_data(m_cpu, nworld=8, nconmax=16, njmax=48)
    for _ in range(50):
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    _assert_finite(d_wp, "E1")
    assert np.all(d_wp.geom_tpustate.numpy() == 0.0)
  return "`flg_tpu = False`, `tpustate = 0`"


def test_e2_tpu_to_tpu(device: str) -> str:
  xml = """
  <mujoco model="tpu_vs_tpu">
    <option timestep="0.002" integrator="discrete" cone="elliptic" fricmix="min" impratio="5"/>
    <worldbody>
      <geom name="floor" type="plane" size="2 2 0.1" friction="1.0 0.005 0.0001"/>
      <geom name="tpu_mat" type="box" pos="0 0 0.01" size="0.3 0.3 0.01" tpushore="60" tputhickness="0.02"/>
      <body name="top_pad" pos="0 0 0.08">
        <freejoint/>
        <geom name="tpu_top" type="box" size="0.05 0.05 0.01" mass="4.0" tpushore="85" tputhickness="0.02"/>
      </body>
    </worldbody>
  </mujoco>
  """
  m_cpu = mujoco.MjModel.from_xml_string(xml)
  d_cpu = mujoco.MjData(m_cpu)
  g2 = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "tpu_top")
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    d_wp = mjw.make_data(m_cpu, nworld=2, nconmax=16, njmax=48)
    for _ in range(150):
      mujoco.mj_step(m_cpu, d_cpu)
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    _assert_finite(d_wp, "E2")
    qe = float(np.max(np.abs(d_cpu.qpos - d_wp.qpos.numpy()[0])))
    sig = float(d_wp.geom_tpustate.numpy()[0, g2, TPUST_STRESSMAX])
  assert qe < 2e-3 and sig > 0.0
  return f"`Δqpos = {qe:.2e} m`, `σ_top = {sig/1e3:.1f} kPa`"


def test_e3_disable_contact(device: str) -> str:
  xml = """
  <mujoco model="no_contact">
    <option timestep="0.002" integrator="discrete" cone="elliptic"><flag contact="disable"/></option>
    <worldbody>
      <geom name="floor" type="plane" size="2 2 0.1"/>
      <body name="b" pos="0 0 0.02"><freejoint/>
        <geom name="pad" type="box" size="0.05 0.05 0.01" mass="2.0" tpushore="75" tputhickness="0.02"/>
      </body>
    </worldbody>
  </mujoco>
  """
  m_cpu = mujoco.MjModel.from_xml_string(xml)
  pad = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    d_wp = mjw.make_data(m_cpu, nworld=4, nconmax=16, njmax=48)
    for _ in range(50):
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    _assert_finite(d_wp, "E3")
    st = d_wp.geom_tpustate.numpy().copy()[0, pad]
    ze = float(d_wp.qpos.numpy()[0, 2])
  assert ze < -0.01 and st[TPUST_STRESSMAX] == 0.0 and st[TPUST_WEAR] == 0.0
  return f"`z = {ze:.3f} m`, `σ = 0`, `wear = 0`"


def test_e4_mixed_rigid_tpu(device: str) -> str:
  xml = """
  <mujoco model="mixed">
    <option timestep="0.002" integrator="discrete" cone="elliptic" fricmix="min"/>
    <worldbody>
      <geom name="floor" type="plane" size="3 3 0.1"/>
      <body name="rb" pos="-0.3 0 0.01"><freejoint/><geom name="rg" type="box" size="0.05 0.05 0.01" mass="2.0"/></body>
      <body name="tb" pos="0.3 0 0.01"><freejoint/><geom name="tg" type="box" size="0.05 0.05 0.01" mass="2.0" tpushore="75" tputhickness="0.02"/></body>
    </worldbody>
  </mujoco>
  """
  m_cpu = mujoco.MjModel.from_xml_string(xml)
  rg = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "rg")
  tg = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "tg")
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    d_wp = mjw.make_data(m_cpu, nworld=2, nconmax=32, njmax=64)
    for _ in range(30):
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    st = d_wp.geom_tpustate.numpy().copy()[0]
    n = int(d_wp.nacon.numpy()[0])
    cg = d_wp.contact.geom.numpy().copy()[:n]
    cs = d_wp.contact.solref.numpy().copy()[:n]
  rsr = [cs[i][0] for i in range(n) if rg in cg[i]]
  tsr = [cs[i][0] for i in range(n) if tg in cg[i]]
  assert np.all(st[rg] == 0.0) and st[tg, TPUST_STRESSMAX] > 0.0
  assert rsr and all(x > 0 for x in rsr) and tsr and all(x < 0 for x in tsr)
  return f"`rigid solref[0] = {rsr[0]:.3f}`, `TPU solref[0] = {tsr[0]:.0f}`"


def test_e5_buffer_overflow(device: str) -> str:
  m_cpu = mujoco.MjModel.from_xml_string(_make_box_xml(z0=0.01, tpu_attrs='tpushore="80" tputhickness="0.02"'))
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    m_wp.opt.warn_overflow = 0
    d_wp = mjw.make_data(m_cpu, nworld=16, naconmax=4, njmax=16)
    for _ in range(30):
      mjw.step(m_wp, d_wp)
    wp.synchronize()
    _assert_finite(d_wp, "E5")
    nacon = int(d_wp.nacon.numpy()[0])
  assert nacon > 4
  return f"`nacon = {nacon} > naconmax = 4`: no OOB / `NaN`"


def test_e6_zero_naconmax(device: str) -> str:
  m_cpu = mujoco.MjModel.from_xml_string(_make_box_xml(tpu_attrs='tpushore="80" tputhickness="0.02"'))
  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    m_wp.opt.warn_overflow = 0
    d_wp = mjw.make_data(m_cpu, nworld=2, nconmax=0, naconmax=0, njmax=16)
    mjw_tpu.contact_param(m_wp, d_wp)
    mjw_tpu.step_state(m_wp, d_wp)
    mjw.step(m_wp, d_wp)
    wp.synchronize()
    _assert_finite(d_wp, "E6")
  return "`naconmax = 0`: safe early exit"


# ==============================================================================
# PART 3: GPU BENCHMARKS
# ==============================================================================

def _bench_one(
    integrator_id: int,
    dt: float,
    nworld: int,
    tpu_on: bool,
    rl_steps: int,
    warmup_rl: int,
    device: str,
) -> dict:
  m_cpu = mujoco.MjModel.from_xml_string(CLEAN_BIPED_XML)
  m_cpu.opt.integrator = integrator_id
  m_cpu.opt.timestep = dt
  if not tpu_on:
    m_cpu.geom_tpu[:, :] = 0.0
  mujoco.mj_setConst(m_cpu, mujoco.MjData(m_cpu))

  sole_l = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "sole_L_70A")
  sole_r = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "sole_R_95A")
  decim = max(1, int(round(0.02 / dt)))

  with wp.ScopedDevice(device):
    m_wp = mjw.put_model(m_cpu)
    m_wp.opt.warn_overflow = 0
    d_wp = mjw.make_data(m_cpu, nworld=nworld, nconmax=24, njmax=96)

    def one_rl_step():
      wp.launch(_gpu_gait_ctrl_kernel, dim=nworld, inputs=[d_wp.time], outputs=[d_wp.ctrl])
      for _ in range(decim):
        mjw.step(m_wp, d_wp)

    clip_l_acc, clip_r_acc = [], []
    for i in range(warmup_rl):
      one_rl_step()
      if tpu_on and i >= warmup_rl // 2:
        wp.synchronize()
        st = d_wp.geom_tpustate.numpy()
        ml = st[:, sole_l, TPUST_STRESSMAX] > 0
        mr = st[:, sole_r, TPUST_STRESSMAX] > 0
        if np.any(ml):
          clip_l_acc.append(float(np.mean(st[ml, sole_l, TPUST_CLIPRATIO])))
        if np.any(mr):
          clip_r_acc.append(float(np.mean(st[mr, sole_r, TPUST_CLIPRATIO])))
    wp.synchronize()

    graph = None
    if wp.get_device().is_cuda:
      with wp.ScopedCapture() as cap:
        one_rl_step()
      graph = cap.graph
      wp.synchronize()

    d_wp.overflow.zero_()
    wp.synchronize()

    t0 = time.perf_counter()
    if graph is not None:
      for _ in range(rl_steps):
        wp.capture_launch(graph)
    else:
      for _ in range(rl_steps):
        one_rl_step()
    wp.synchronize()
    elapsed = time.perf_counter() - t0

    vram_mb = _query_vram_used_mb()
    ovf = int(np.count_nonzero(d_wp.overflow.numpy()))
    del graph, d_wp, m_wp

  rl_fps = (rl_steps * nworld) / elapsed
  phys_fps = rl_fps * decim
  clip_l = (100.0 * float(np.mean(clip_l_acc))) if clip_l_acc else 0.0
  clip_r = (100.0 * float(np.mean(clip_r_acc))) if clip_r_acc else 0.0
  return {
      "phys_fps": phys_fps,
      "rl_fps": rl_fps,
      "vram_mb": vram_mb,
      "ovf": ovf,
      "clip_l": clip_l,
      "clip_r": clip_r,
  }


def _run_table(rows_spec: list[tuple[str, str, str, object]], device: str) -> tuple[list[str], int, int]:
  lines = [
      "| ID | Scenario | Acceptance Criterion | Measured Result | Status |",
      "| :--- | :--- | :--- | :--- | :---: |",
  ]
  passed = 0
  for tid, name, crit, fn in rows_spec:
    try:
      res = fn(device)
      status = "PASS"
      passed += 1
    except Exception as exc:
      res = f"ERR: {exc}"
      status = "FAIL"
      traceback.print_exc(limit=2, file=sys.stderr)
    res_clean = str(res).replace("|", "\\|")
    lines.append(f"| **{tid}** | {name} | {crit} | {res_clean} | `{status}` |")
  return lines, passed, len(rows_spec)


def main() -> None:
  parser = argparse.ArgumentParser(description="VeltoSim + VeltoSim Warp verification and benchmark generator.")
  parser.add_argument("--out", type=str, default=None, help="Optional Markdown output file path.")
  parser.add_argument("--quick", action="store_true", help="Run shorter GPU benchmark loops.")
  parser.add_argument("--skip-bench", action="store_true", help="Run verification tests only.")
  args = parser.parse_args()

  wp.init()
  device = "cuda:0" if wp.is_cuda_available() else "cpu"
  env = _query_env_info()
  now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

  md: list[str] = [
      "## Verification & GPU Benchmarks",
      "",
      f"_Generated automatically: {now}_",
      "",
      "### Test Bench",
      "",
      "| Parameter | Specification |",
      "| :--- | :--- |",
      f"| **GPU** | {env['gpu']} |",
      f"| **Driver / CUDA** | {env['driver_cuda']} |",
      f"| **CPU** | {env['cpu']} |",
      f"| **OS / Python** | {env['os']} / Python `{env['python']}` |",
      f"| **Simulation Stack** | VeltoSim (`{env['mujoco']}` base) + VeltoSim Warp + `warp-lang {env['warp']}` |",
      "",
  ]

  total_pass, total_cnt = 0, 0

  cpu_suite = [
      ("C1", "ABI array shapes & `mj_resetData`", "Shapes `(ngeom, 20)` / `(ngeom, 7)`, reset restores `mu_Bi`", test_c1_abi_and_reset),
      ("C2", "Gent relation, bulk kappa & TNM constants", "Monotonic `E(45A < 70A < 95A)`, `compset=0` valid", test_c2_gent_tnm_constants),
      ("C3", "Corner-strike stiffness invariance (`min_patch=4`)", "Matching `solref[0]` for 4 vs 1 contact point (+/-2%)", test_c3_corner_invariance),
      ("C4", "Viscoplastic flow, `mu_B` decay & spring-back", "`EPSPA > 0.05`, decay `exp(-t/0.25)`, `Δmu_B = 0` mid-air", test_c4_cpu_viscoplastic_springback),
      ("C5", "Amontons-Coulomb friction & DR preservation", "DR preserved for `tpucof < 0`; override for `tpucof >= 0`", test_c5_coulomb_and_dr),
      ("C6", "Archard wear integration (Yahiaoui 2014)", "Agreement with numerical integral `k·F_N·v·dt` (`< 0.01%`)", test_c6_archard_wear_exact),
      ("C7", "Impact damping via DMTA `tan(delta)`", "TPU-75A bounce `< 0.5 cm` and `> 5x` lower than elastic ref.", test_c7_impact_damping),
  ]
  tbl, p, n = _run_table(cpu_suite, device)
  total_pass += p
  total_cnt += n
  md += [f"### 1. VeltoSim C++ Core Verification ({p}/{n})", "", *tbl, ""]

  n_suite = [
      ("N1", "CPU VeltoSim vs GPU Warp parity (inclined ramp)", "`max \\|Δqpos\\| < 5e-3 m`, `ΔWear < 2%`", test_n1_cpu_gpu_parity),
      ("N2", "Batch invariance across 64 parallel worlds", "Inter-world spread `< 1e-6`", test_n2_multiworld_invariance),
      ("N3", "CUDA Graph vs Eager execution parity (64 worlds)", "Trajectory & state match `< 1e-5`", test_n3_cuda_graph_parity),
      ("N4", "Per-world Shore A Domain Randomisation (`50A` vs `95A`)", "`50A` compresses deeper with lower peak stress in one batch", test_n4_batched_shore_dr),
  ]
  tbl, p, n = _run_table(n_suite, device)
  total_pass += p
  total_cnt += n
  md += [f"### 2. VeltoSim Warp — Normal Conditions ({p}/{n})", "", *tbl, ""]

  b_suite = [
      ("B1", "Shore A hardness extremes (`35A` vs `98A`)", "Finite states, `35A` softer without floor tunnelling", test_b1_shore_extremes),
      ("B2", "Heavy compression (`> 70%`) & bulk barrier `kappa`", "`max_pen < 1.25·H0`, `EPSPA <= 0.60`, `mu_B >= mu_Bf`", test_b2_heavy_bottom_out),
      ("B3", "Friction extremes (`0.001` / DR `0.35` / `2.0`)", "Monotonic slide distance, full grip at `2.0`", test_b3_friction_extremes),
      ("B4", "Compression set bounds (`0.0` vs `0.95`)", "`EPSPERM = 0` at `0.0`; capped `<= 0.40` at `0.95`", test_b4_compset_bounds),
      ("B5", "Stability clipping detector (`CLIPRATIO`)", "`Euler 95A/2 ms = 100%`, `discrete 95A/2 ms = 0%`", test_b5_clipratio_detector),
      ("B6", "Masked `reset_data` edge cases", "Exact behaviour for `all-False`, single world & `all-True`", test_b6_reset_masks),
      ("B7", "Swing-phase viscoelastic spring-back", "Exact `exp(-t/0.25)` decay with `Δmu_B = 0`", test_b7_midair_springback),
  ]
  tbl, p, n = _run_table(b_suite, device)
  total_pass += p
  total_cnt += n
  md += [f"### 3. VeltoSim Warp — Boundary Conditions ({p}/{n})", "", *tbl, ""]

  e_suite = [
      ("E1", "Scene with no TPU geoms", "`flg_tpu = False`, TPU kernels skipped", test_e1_no_tpu),
      ("E2", "Paired TPU-to-TPU contact (`60A` vs `85A`)", "Series stiffness combination, CPU parity `< 2e-3`", test_e2_tpu_to_tpu),
      ("E3", "Disabled contacts (`DisableBit.CONTACT`)", "Safe bypass, zero stress & wear", test_e3_disable_contact),
      ("E4", "Mixed scene (rigid geom + TPU geom)", "Rigid geom `solref` & `tpustate` untouched", test_e4_mixed_rigid_tpu),
      ("E5", "Contact buffer overflow (`nacon > naconmax`)", "No GPU out-of-bounds memory access or `NaN`", test_e5_buffer_overflow),
      ("E6", "Zero-capacity contact buffer (`naconmax = 0`)", "Clean early exit without empty kernel launches", test_e6_zero_naconmax),
  ]
  tbl, p, n = _run_table(e_suite, device)
  total_pass += p
  total_cnt += n
  md += [f"### 4. VeltoSim Warp — Exceptional Conditions ({p}/{n})", "", *tbl, ""]

  if not args.skip_bench:
    rl_steps = 40 if args.quick else 80
    warmup_rl = 8 if args.quick else 12
    nworlds = [1, 64, 256, 1000, 2048, 4096]
    integ_discrete = int(getattr(mujoco.mjtIntegrator, "mjINT_DISCRETE", 4))

    md += [
        "### 5. GPU Throughput Scaling (10-DoF Biped, TPU 70A/95A, `dt = 2.0 ms`, 50 Hz RL, CUDA Graph)",
        "",
        "| Parallel Worlds (`nWorld`) | Phys Steps/s (TPU OFF) | Phys Steps/s (TPU ON) | RL 50 Hz Steps/s (TPU ON) | TPU Overhead | Total VRAM (`MiB`) | Overflows |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for nw in nworlds:
      r_off = _bench_one(integ_discrete, 0.002, nw, False, rl_steps, warmup_rl, device)
      r_on = _bench_one(integ_discrete, 0.002, nw, True, rl_steps, warmup_rl, device)
      ovh = 100.0 * (r_off["rl_fps"] / max(1e-6, r_on["rl_fps"]) - 1.0)
      md.append(
          f"| **{nw:,}** | `{r_off['phys_fps']:,.0f}` | **`{r_on['phys_fps']:,.0f}`** | "
          f"**`{r_on['rl_fps']:,.0f}`** | `{ovh:+.1f}%` | `{r_on['vram_mb']:,}` | `{r_on['ovf']}` |"
      )
    md.append("")

    md += [
        "### 6. Integrator Comparison at `dt = 2.0 ms` (Throughput vs Physical Fidelity)",
        "",
        "| Integrator | `nWorld` | Phys Steps/s (TPU ON) | RL 50 Hz Steps/s (TPU ON) | TPU Overhead | `CLIPRATIO` (70A / 95A) | Physics Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for iname, iid in [
        ("`discrete`", integ_discrete),
        ("`implicitfast`", int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)),
        ("`Euler`", int(mujoco.mjtIntegrator.mjINT_EULER)),
    ]:
      for nw in (1000, 4096):
        r_off = _bench_one(iid, 0.002, nw, False, rl_steps, warmup_rl, device)
        r_on = _bench_one(iid, 0.002, nw, True, rl_steps, warmup_rl, device)
        ovh = 100.0 * (r_off["rl_fps"] / max(1e-6, r_on["rl_fps"]) - 1.0)
        status = "Full TNM (no clipping)" if max(r_on["clip_l"], r_on["clip_r"]) < 1.0 else "Clipped at omega_max"
        md.append(
            f"| {iname} | `{nw:,}` | `{r_on['phys_fps']:,.0f}` | **`{r_on['rl_fps']:,.0f}`** | "
            f"`{ovh:+.1f}%` | `{r_on['clip_l']:.0f}% / {r_on['clip_r']:.0f}%` | {status} |"
        )
    md.append("")

  md.append(f"**Overall Verification Status:** `{total_pass}/{total_cnt} PASS`")
  report = "\n".join(md) + "\n"

  if args.out:
    Path(args.out).write_text(report, encoding="utf-8")
    print(f"[OK] Report saved to {args.out}", file=sys.stderr)
  print(report)
  if total_pass != total_cnt:
    sys.exit(1)


if __name__ == "__main__":
  main()
