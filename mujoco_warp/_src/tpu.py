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

# Copyright 2026
# TPU Three Network Model (TNM), Archard wear, and stress telemetry for MuJoCo Warp.

from typing import Optional

import warp as wp

from .types import ConeType
from .types import ContactType
from .types import Data
from .types import DisableBit
from .types import FricMix
from .types import GeomType
from .types import IntegratorType
from .types import Model
from .types import vec5
from .warp_util import event_scope

# Indices into Model.geom_tpu (size 20, matching include/mujoco/mjmodel.h)
TPU_SHORE = 0
TPU_COMPSET = 1
TPU_COF = 2
TPU_THICKNESS = 3
TPU_E = 4
TPU_KAPPA = 5
TPU_MUA = 6
TPU_MUBI = 7
TPU_MUBF = 8
TPU_MUC = 9
TPU_LAMBDALOCK = 10
TPU_TAUHATA = 11
TPU_TAUHATB = 12
TPU_MA = 13
TPU_MB = 14
TPU_BETA = 15
TPU_APRESS = 16
TPU_WEARK = 17
TPU_AREA = 18
TPU_TANDELTA = 19

# Indices into Data.geom_tpustate (size 7, matching include/mujoco/mjmodel.h)
TPUST_MUB = 0
TPUST_EPSPA = 1
TPUST_EPSPB = 2
TPUST_EPSPERM = 3
TPUST_WEAR = 4
TPUST_STRESSMAX = 5
TPUST_CLIPRATIO = 6

_TPU_MINVAL = 1.0e-12
_TPU_MINMU = 1.0e-5
_INV_SQRT3 = 0.5773502691896258


@wp.func
def _inv_langevin(x: float) -> float:
  """Jedynak rational approximation of inverse Langevin function L^{-1}(x)."""
  x = wp.clamp(x, 0.0, 0.995)
  num = x * (3.0 - 2.6 * x + 0.7 * x * x)
  den = (1.0 - x) * (1.0 + 0.1 * x)
  return num / den


@wp.func
def _tpu_thickness(
  geom_tpu_in: wp.array3d[float],
  geom_aabb_in: wp.array3d[wp.vec3],
  wid_tpu: int,
  wid_aabb: int,
  g: int,
) -> float:
  """Effective TPU layer thickness H0 [m] for geom g."""
  h_cfg = geom_tpu_in[wid_tpu, g, TPU_THICKNESS]
  if h_cfg > 0.0:
    return h_cfg
  half = geom_aabb_in[wid_aabb, g, 1]
  hmin = wp.min(wp.abs(half[0]), wp.min(wp.abs(half[1]), wp.abs(half[2])))
  return wp.max(1.0e-3, 2.0 * hmin)


@wp.func
def _tpu_network_stress(mu: float, lambda_e: float, inv_lambda_lock: float, inv_L0: float) -> float:
  """Uniaxial compressive Cauchy stress [Pa] of one isothermal TNM network (Tufekci 2026, Eq. 7-9)."""
  lambda_e = wp.clamp(lambda_e, 0.15, 4.0)
  inv_lam = 1.0 / lambda_e
  lam_chain = wp.sqrt((lambda_e * lambda_e + 2.0 * inv_lam) / 3.0)
  langevin_ratio = _inv_langevin(lam_chain * inv_lambda_lock) * inv_L0
  return (mu / lam_chain) * langevin_ratio * (inv_lam - lambda_e * lambda_e)


@wp.func
def _eval_contact_stiffness(
  geom_type_in: wp.array[int],
  geom_aabb_in: wp.array3d[wp.vec3],
  geom_tpu_in: wp.array3d[float],
  geom_tpustate_in: wp.array3d[float],
  worldid: int,
  wid_tpu: int,
  wid_aabb: int,
  g: int,
  pen: float,
  npatch: int,
) -> wp.vec2:
  """Returns vec2(k_sec [N/m], tan_delta) for one TPU geom including bulk bottom-out barrier."""
  H0 = _tpu_thickness(geom_tpu_in, geom_aabb_in, wid_tpu, wid_aabb, g)
  gtype = geom_type_in[g]
  min_patch = 4 if (gtype == GeomType.BOX or gtype == GeomType.MESH or gtype == GeomType.SDF) else 1
  n_eff = wp.max(min_patch, npatch)
  area_pt = geom_tpu_in[wid_tpu, g, TPU_AREA] / float(n_eff)

  muA = geom_tpu_in[wid_tpu, g, TPU_MUA]
  muB_st = geom_tpustate_in[worldid, g, TPUST_MUB]
  muB = muB_st if muB_st > 0.0 else geom_tpu_in[wid_tpu, g, TPU_MUBI]
  muC = geom_tpu_in[wid_tpu, g, TPU_MUC]
  inv_lock = 1.0 / wp.max(1.05, geom_tpu_in[wid_tpu, g, TPU_LAMBDALOCK])
  inv_L0 = 1.0 / wp.max(1.0e-6, _inv_langevin(inv_lock))
  tandelta = geom_tpu_in[wid_tpu, g, TPU_TANDELTA]

  if pen <= 1.0e-7 * H0:
    k_tan = 3.0 * (muA + muB + muC) * area_pt / H0
    return wp.vec2(k_tan, tandelta)

  eps_raw = pen / H0
  eps = wp.min(0.80, eps_raw)
  lam = 1.0 - eps

  lamA_p = wp.max(0.25, 1.0 - geom_tpustate_in[worldid, g, TPUST_EPSPA])
  lamB_p = wp.max(0.25, 1.0 - geom_tpustate_in[worldid, g, TPUST_EPSPB])

  sigA = _tpu_network_stress(muA, lam / lamA_p, inv_lock, inv_L0)
  sigB = _tpu_network_stress(muB, lam / lamB_p, inv_lock, inv_L0)
  sigC = _tpu_network_stress(muC, lam, inv_lock, inv_L0)
  sig_tot = wp.max(0.0, sigA + sigB + sigC)

  pen_tnm = wp.min(pen, 0.80 * H0)
  k_floor = 3.0 * muC * area_pt / H0
  k_sec = wp.max(k_floor, (sig_tot * area_pt) / pen_tnm)

  # Confined bulk bottom-out barrier above 70% compression (Eq. 10 bulk modulus kappa)
  if eps_raw > 0.70:
    over = wp.min(10.0, (eps_raw - 0.70) / 0.30)
    h_rem = wp.max(0.05 * H0, H0 - pen)
    k_back = (geom_tpu_in[wid_tpu, g, TPU_KAPPA] * area_pt / h_rem) * over * over
    k_sec += k_back

  return wp.vec2(k_sec, tandelta)


@wp.kernel
def _count_tpu_contacts_kernel(
  # Model:
  geom_tpu_in: wp.array3d[float],
  # Data in:
  nacon_in: wp.array[int],
  contact_geom_in: wp.array[wp.vec2i],
  contact_worldid_in: wp.array[int],
  contact_type_in: wp.array[int],
  contact_dist_in: wp.array[float],
  contact_includemargin_in: wp.array[float],
  # Data out:
  tpu_con_cnt_out: wp.array2d[int],
):
  conid = wp.tid()
  if conid >= wp.min(nacon_in[0], contact_geom_in.shape[0]):
    return

  ctype = contact_type_in[conid]
  if (ctype & int(ContactType.CONSTRAINT)) == 0:
    return

  # Count contacts that are active (or speculative)
  if contact_dist_in[conid] >= contact_includemargin_in[conid] and (ctype & int(ContactType.SPECULATIVE)) == 0:
    return

  worldid = contact_worldid_in[conid]
  wid_tpu = worldid % geom_tpu_in.shape[0]
  g = contact_geom_in[conid]
  g1 = g[0]
  g2 = g[1]

  if g1 >= 0 and geom_tpu_in[wid_tpu, g1, TPU_SHORE] > 0.0:
    wp.atomic_add(tpu_con_cnt_out, worldid, g1, 1)
  if g2 >= 0 and geom_tpu_in[wid_tpu, g2, TPU_SHORE] > 0.0:
    wp.atomic_add(tpu_con_cnt_out, worldid, g2, 1)


@wp.kernel
def _tpu_contact_param_kernel(
  # Model:
  opt_timestep_in: wp.array[float],
  opt_integrator: int,
  opt_disableflags: int,
  opt_fricmix: int,
  geom_type_in: wp.array[int],
  geom_bodyid_in: wp.array[int],
  geom_aabb_in: wp.array3d[wp.vec3],
  geom_friction_in: wp.array2d[wp.vec3],
  geom_tpu_in: wp.array3d[float],
  body_invweight0_in: wp.array2d[wp.vec2],
  # Data in:
  nacon_in: wp.array[int],
  contact_geom_in: wp.array[wp.vec2i],
  contact_worldid_in: wp.array[int],
  contact_type_in: wp.array[int],
  contact_dist_in: wp.array[float],
  contact_includemargin_in: wp.array[float],
  geom_tpustate_in: wp.array3d[float],
  tpu_con_cnt_in: wp.array2d[int],
  # Data out:
  contact_friction_out: wp.array[vec5],
  contact_solref_out: wp.array[wp.vec2],
  contact_solreffriction_out: wp.array[wp.vec2],
  contact_solimp_out: wp.array[vec5],
):
  conid = wp.tid()
  if conid >= wp.min(nacon_in[0], contact_geom_in.shape[0]):
    return

  if (contact_type_in[conid] & int(ContactType.CONSTRAINT)) == 0:
    return

  worldid = contact_worldid_in[conid]
  wid_tpu = worldid % geom_tpu_in.shape[0]
  g = contact_geom_in[conid]
  g1 = g[0]
  g2 = g[1]

  is_tpu1 = g1 >= 0 and geom_tpu_in[wid_tpu, g1, TPU_SHORE] > 0.0
  is_tpu2 = g2 >= 0 and geom_tpu_in[wid_tpu, g2, TPU_SHORE] > 0.0
  if not is_tpu1 and not is_tpu2:
    return

  # 1. Explicit TPU COF only when tpucof >= 0 (preserves RL DR on geom_friction when tpucof < 0)
  has_cof1 = is_tpu1 and geom_tpu_in[wid_tpu, g1, TPU_COF] >= 0.0
  has_cof2 = is_tpu2 and geom_tpu_in[wid_tpu, g2, TPU_COF] >= 0.0
  if has_cof1 or has_cof2:
    wid_fr = worldid % geom_friction_in.shape[0]
    fr_old = contact_friction_out[conid]
    mu1 = (
      wp.max(_TPU_MINMU, geom_tpu_in[wid_tpu, g1, TPU_COF])
      if has_cof1
      else (wp.max(_TPU_MINMU, geom_friction_in[wid_fr, g1][0]) if g1 >= 0 else fr_old[0])
    )
    mu2 = (
      wp.max(_TPU_MINMU, geom_tpu_in[wid_tpu, g2, TPU_COF])
      if has_cof2
      else (wp.max(_TPU_MINMU, geom_friction_in[wid_fr, g2][0]) if g2 >= 0 else fr_old[0])
    )
    if opt_fricmix == int(FricMix.MIN):
      mu_slide = wp.min(mu1, mu2)
    elif opt_fricmix == int(FricMix.GEOMETRIC):
      mu_slide = wp.sqrt(mu1 * mu2)
    else:
      mu_slide = wp.max(mu1, mu2)

    old_mu = wp.max(_TPU_MINMU, fr_old[0])
    ratio = mu_slide / old_mu
    contact_friction_out[conid] = vec5(
      mu_slide,
      mu_slide,
      wp.max(_TPU_MINMU, fr_old[2] * ratio),
      wp.max(_TPU_MINMU, fr_old[3] * ratio),
      wp.max(_TPU_MINMU, fr_old[4] * ratio),
    )

  # 2. Map TNM secant stiffness and DMTA damping into direct solref/solimp
  b1 = geom_bodyid_in[g1] if g1 >= 0 else 0
  b2 = geom_bodyid_in[g2] if g2 >= 0 else 0
  wid_iw = worldid % body_invweight0_in.shape[0]
  diagA = body_invweight0_in[wid_iw, b1][0] + body_invweight0_in[wid_iw, b2][0]
  if diagA <= _TPU_MINVAL:
    return

  wid_aabb = worldid % geom_aabb_in.shape[0]
  pen = wp.max(0.0, contact_includemargin_in[conid] - contact_dist_in[conid])

  if is_tpu1 and is_tpu2:
    np1 = wp.max(1, tpu_con_cnt_in[worldid, g1])
    np2 = wp.max(1, tpu_con_cnt_in[worldid, g2])
    kt1 = _eval_contact_stiffness(
      geom_type_in, geom_aabb_in, geom_tpu_in, geom_tpustate_in, worldid, wid_tpu, wid_aabb, g1, 0.5 * pen, np1
    )
    kt2 = _eval_contact_stiffness(
      geom_type_in, geom_aabb_in, geom_tpu_in, geom_tpustate_in, worldid, wid_tpu, wid_aabb, g2, 0.5 * pen, np2
    )
    k_phys = (kt1[0] * kt2[0]) / wp.max(_TPU_MINVAL, kt1[0] + kt2[0])
    tandelta = 0.5 * (kt1[1] + kt2[1])
  else:
    gtpu = g1 if is_tpu1 else g2
    npatch = wp.max(1, tpu_con_cnt_in[worldid, gtpu])
    kt = _eval_contact_stiffness(
      geom_type_in, geom_aabb_in, geom_tpu_in, geom_tpustate_in, worldid, wid_tpu, wid_aabb, gtpu, pen, npatch
    )
    k_phys = kt[0]
    tandelta = kt[1]

  imp = 0.95
  one_minus_imp = 0.05
  k_dir = one_minus_imp * k_phys * diagA
  dt = opt_timestep_in[worldid % opt_timestep_in.shape[0]]

  zeta = wp.clamp(0.70 + 1.5 * tandelta, 0.70, 1.10)

  is_metric = opt_integrator == int(IntegratorType.DISCRETE)
  refsafe_disabled = (opt_disableflags & int(DisableBit.REFSAFE)) != 0
  if dt > 0.0 and (not is_metric) and (not refsafe_disabled):
    omega_max = 0.15 / (dt * wp.max(1.0, zeta))
    k_dir_max = omega_max * omega_max
    if k_dir > k_dir_max:
      k_dir = k_dir_max
      zeta = wp.max(zeta, 1.0)

  b_dir = 2.0 * zeta * wp.sqrt(wp.max(_TPU_MINVAL, k_dir))

  contact_solref_out[conid] = wp.vec2(-k_dir, -b_dir)
  contact_solimp_out[conid] = vec5(imp, imp, 0.001, 0.5, 2.0)

  srf = contact_solreffriction_out[conid]
  if srf[0] == 0.0 and srf[1] == 0.0:
    contact_solreffriction_out[conid] = wp.vec2(wp.max(0.02, 4.0 * dt), 1.0)


@wp.func
def _contact_normal_force(
  opt_cone: int,
  condim: int,
  adhesion: float,
  worldid: int,
  conid: int,
  contact_efc_address_in: wp.array2d[int],
  efc_force_in: wp.array2d[float],
) -> float:
  efc_adr0 = contact_efc_address_in[conid, 0]
  if efc_adr0 < 0:
    return 0.0

  fn = float(0.0)
  if opt_cone == int(ConeType.PYRAMIDAL):
    if condim == 1:
      fn = efc_force_in[worldid, efc_adr0]
    else:
      for i in range(condim - 1):
        fn += efc_force_in[worldid, contact_efc_address_in[conid, 2 * i]]
        fn += efc_force_in[worldid, contact_efc_address_in[conid, 2 * i + 1]]
  else:
    fn = efc_force_in[worldid, efc_adr0]

  return wp.max(0.0, fn - adhesion)


@wp.func
def _contact_slip_speed(
  b1: int,
  b2: int,
  worldid: int,
  con_pos: wp.vec3,
  con_frame: wp.mat33,
  con_surfacevel: wp.vec3,
  body_rootid_in: wp.array[int],
  subtree_com_in: wp.array2d[wp.vec3],
  cvel_in: wp.array2d[wp.spatial_vector],
) -> float:
  v1 = wp.vec3(0.0, 0.0, 0.0)
  v2 = wp.vec3(0.0, 0.0, 0.0)

  if b1 > 0:
    cv1 = cvel_in[worldid, b1]
    r1 = con_pos - subtree_com_in[worldid, body_rootid_in[b1]]
    v1 = wp.spatial_bottom(cv1) + wp.cross(wp.spatial_top(cv1), r1)

  if b2 > 0:
    cv2 = cvel_in[worldid, b2]
    r2 = con_pos - subtree_com_in[worldid, body_rootid_in[b2]]
    v2 = wp.spatial_bottom(cv2) + wp.cross(wp.spatial_top(cv2), r2)

  vrel = v2 - v1
  t1 = wp.vec3(con_frame[1, 0], con_frame[1, 1], con_frame[1, 2])
  t2 = wp.vec3(con_frame[2, 0], con_frame[2, 1], con_frame[2, 2])
  vt1 = wp.dot(vrel, t1) - con_surfacevel[0]
  vt2 = wp.dot(vrel, t2) - con_surfacevel[1]
  return wp.sqrt(vt1 * vt1 + vt2 * vt2)


@wp.kernel
def _tpu_accumulate_contacts_kernel(
  # Model:
  opt_timestep_in: wp.array[float],
  opt_cone: int,
  opt_integrator: int,
  opt_disableflags: int,
  geom_bodyid_in: wp.array[int],
  geom_tpu_in: wp.array3d[float],
  body_rootid_in: wp.array[int],
  # Data in:
  nacon_in: wp.array[int],
  contact_geom_in: wp.array[wp.vec2i],
  contact_worldid_in: wp.array[int],
  contact_type_in: wp.array[int],
  contact_dim_in: wp.array[int],
  contact_dist_in: wp.array[float],
  contact_includemargin_in: wp.array[float],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_solref_in: wp.array[wp.vec2],
  contact_adhesion_in: wp.array[float],
  contact_surfacevel_in: wp.array[wp.vec3],
  contact_efc_address_in: wp.array2d[int],
  efc_force_in: wp.array2d[float],
  subtree_com_in: wp.array2d[wp.vec3],
  cvel_in: wp.array2d[wp.spatial_vector],
  # Data out (accumulators):
  tpu_fn_acc_out: wp.array2d[float],
  tpu_pen_max_out: wp.array2d[float],
  tpu_wear_acc_out: wp.array2d[float],
  tpu_con_cnt_out: wp.array2d[int],
  tpu_clip_cnt_out: wp.array2d[int],
):
  conid = wp.tid()
  if conid >= wp.min(nacon_in[0], contact_geom_in.shape[0]):
    return

  if (contact_type_in[conid] & int(ContactType.CONSTRAINT)) == 0:
    return
  if contact_efc_address_in[conid, 0] < 0:
    return

  worldid = contact_worldid_in[conid]
  wid_tpu = worldid % geom_tpu_in.shape[0]
  g = contact_geom_in[conid]
  g1 = g[0]
  g2 = g[1]
  t1 = g1 >= 0 and geom_tpu_in[wid_tpu, g1, TPU_SHORE] > 0.0
  t2 = g2 >= 0 and geom_tpu_in[wid_tpu, g2, TPU_SHORE] > 0.0
  if not t1 and not t2:
    return

  fn = _contact_normal_force(
    opt_cone,
    contact_dim_in[conid],
    contact_adhesion_in[conid],
    worldid,
    conid,
    contact_efc_address_in,
    efc_force_in,
  )
  if fn <= 0.0:
    return

  dt = opt_timestep_in[worldid % opt_timestep_in.shape[0]]
  if dt <= 0.0:
    return

  is_clipped = int(0)
  check_clip = (opt_integrator != int(IntegratorType.DISCRETE)) and ((opt_disableflags & int(DisableBit.REFSAFE)) == 0)
  sr0 = contact_solref_in[conid][0]
  if check_clip and sr0 < 0.0:
    if t1 and t2:
      td = 0.5 * (geom_tpu_in[wid_tpu, g1, TPU_TANDELTA] + geom_tpu_in[wid_tpu, g2, TPU_TANDELTA])
    else:
      gtpu = g1 if t1 else g2
      td = geom_tpu_in[wid_tpu, gtpu, TPU_TANDELTA]
    zeta = wp.clamp(0.70 + 1.5 * td, 0.70, 1.10)
    omega_max = 0.15 / (dt * wp.max(1.0, zeta))
    if -sr0 >= 0.999 * omega_max * omega_max:
      is_clipped = 1

  pen = wp.max(0.0, contact_includemargin_in[conid] - contact_dist_in[conid])
  b1 = geom_bodyid_in[g1] if g1 >= 0 else 0
  b2 = geom_bodyid_in[g2] if g2 >= 0 else 0
  vslip = _contact_slip_speed(
    b1,
    b2,
    worldid,
    contact_pos_in[conid],
    contact_frame_in[conid],
    contact_surfacevel_in[conid],
    body_rootid_in,
    subtree_com_in,
    cvel_in,
  )
  fn_dl = fn * vslip * dt

  if t1:
    pen1 = 0.5 * pen if t2 else pen
    wp.atomic_add(tpu_fn_acc_out, worldid, g1, fn)
    wp.atomic_max(tpu_pen_max_out, worldid, g1, pen1)
    wp.atomic_add(tpu_wear_acc_out, worldid, g1, fn_dl)
    wp.atomic_add(tpu_con_cnt_out, worldid, g1, 1)
    wp.atomic_add(tpu_clip_cnt_out, worldid, g1, is_clipped)
  if t2:
    pen2 = 0.5 * pen if t1 else pen
    wp.atomic_add(tpu_fn_acc_out, worldid, g2, fn)
    wp.atomic_max(tpu_pen_max_out, worldid, g2, pen2)
    wp.atomic_add(tpu_wear_acc_out, worldid, g2, fn_dl)
    wp.atomic_add(tpu_con_cnt_out, worldid, g2, 1)
    wp.atomic_add(tpu_clip_cnt_out, worldid, g2, is_clipped)


@wp.kernel
def _tpu_integrate_state_kernel(
  # Model:
  opt_timestep_in: wp.array[float],
  geom_aabb_in: wp.array3d[wp.vec3],
  geom_tpu_in: wp.array3d[float],
  # Data in:
  tpu_fn_acc_in: wp.array2d[float],
  tpu_pen_max_in: wp.array2d[float],
  tpu_wear_acc_in: wp.array2d[float],
  tpu_con_cnt_in: wp.array2d[int],
  tpu_clip_cnt_in: wp.array2d[int],
  # Data inout:
  geom_tpustate_inout: wp.array3d[float],
):
  worldid, g = wp.tid()
  wid_tpu = worldid % geom_tpu_in.shape[0]
  shore = geom_tpu_in[wid_tpu, g, TPU_SHORE]
  if shore <= 0.0:
    return

  dt = opt_timestep_in[worldid % opt_timestep_in.shape[0]]
  if dt <= 0.0:
    return

  muB = geom_tpustate_inout[worldid, g, TPUST_MUB]
  if muB <= 0.0:
    muB = geom_tpu_in[wid_tpu, g, TPU_MUBI]
    geom_tpustate_inout[worldid, g, TPUST_MUB] = muB

  # Eq. (3) Yahiaoui (2014): W = k * F_N * L
  geom_tpustate_inout[worldid, g, TPUST_WEAR] += geom_tpu_in[wid_tpu, g, TPU_WEARK] * tpu_wear_acc_in[worldid, g]

  # Equivalent normal stress [Pa] on last step (Aygul 2025)
  fn_g = tpu_fn_acc_in[worldid, g]
  area = wp.max(1.0e-6, geom_tpu_in[wid_tpu, g, TPU_AREA])
  geom_tpustate_inout[worldid, g, TPUST_STRESSMAX] = fn_g / area

  # Fraction of active contacts hitting omega_max stability ceiling
  cnt = tpu_con_cnt_in[worldid, g]
  geom_tpustate_inout[worldid, g, TPUST_CLIPRATIO] = (float(tpu_clip_cnt_in[worldid, g]) / float(cnt)) if cnt > 0 else 0.0

  # Unloaded (swing phase): pure viscoelastic spring-back without softening mu_B in mid-air
  if fn_g <= 0.0:
    rec = wp.exp(-dt / 0.25)
    geom_tpustate_inout[worldid, g, TPUST_EPSPA] *= rec
    geom_tpustate_inout[worldid, g, TPUST_EPSPB] *= rec
    return

  cs_cfg = geom_tpu_in[wid_tpu, g, TPU_COMPSET]
  cs = wp.clamp(cs_cfg, 0.0, 0.95) if cs_cfg >= 0.0 else wp.clamp(0.15 + 0.002 * shore, 0.15, 0.45)

  wid_aabb = worldid % geom_aabb_in.shape[0]
  H0 = _tpu_thickness(geom_tpu_in, geom_aabb_in, wid_tpu, wid_aabb, g)
  eps = wp.min(0.80, tpu_pen_max_in[worldid, g] / H0)
  lam = 1.0 - eps

  muA = geom_tpu_in[wid_tpu, g, TPU_MUA]
  muBf = geom_tpu_in[wid_tpu, g, TPU_MUBF]
  inv_lock = 1.0 / wp.max(1.05, geom_tpu_in[wid_tpu, g, TPU_LAMBDALOCK])
  inv_L0 = 1.0 / wp.max(1.0e-6, _inv_langevin(inv_lock))

  epspA = geom_tpustate_inout[worldid, g, TPUST_EPSPA]
  epspB = geom_tpustate_inout[worldid, g, TPUST_EPSPB]
  lamA_p = wp.max(0.25, 1.0 - epspA)
  lamB_p = wp.max(0.25, 1.0 - epspB)
  sigA = _tpu_network_stress(muA, lam / lamA_p, inv_lock, inv_L0)
  sigB = _tpu_network_stress(muB, lam / lamB_p, inv_lock, inv_L0)

  # Eq. (6) Tufekci (2026): viscoplastic flow rate
  tauA = wp.abs(sigA) * _INV_SQRT3
  tauB = wp.abs(sigB) * _INV_SQRT3
  pA = wp.max(0.0, sigA / 3.0)
  pB = wp.max(0.0, sigB / 3.0)

  apress = geom_tpu_in[wid_tpu, g, TPU_APRESS]
  ratioA = wp.min(1.5, tauA / wp.max(1.0, geom_tpu_in[wid_tpu, g, TPU_TAUHATA] + apress * pA))
  ratioB = wp.min(1.5, tauB / wp.max(1.0, geom_tpu_in[wid_tpu, g, TPU_TAUHATB] + apress * pB))

  gdotA = wp.pow(ratioA, geom_tpu_in[wid_tpu, g, TPU_MA]) if ratioA > 1.0e-4 else 0.0
  gdotB = wp.pow(ratioB, geom_tpu_in[wid_tpu, g, TPU_MB]) if ratioB > 1.0e-4 else 0.0

  # Eq. (5) Tufekci (2026): exact exponential step for Network B shear modulus evolution
  beta = geom_tpu_in[wid_tpu, g, TPU_BETA]
  if gdotA > 0.0 and beta > 0.0:
    decay = wp.exp(-beta * gdotA * dt)
    geom_tpustate_inout[worldid, g, TPUST_MUB] = muBf + (muB - muBf) * decay

  sgnA = 1.0 if sigA >= 0.0 else -1.0
  sgnB = 1.0 if sigB >= 0.0 else -1.0
  dA = wp.min(0.05, gdotA * dt)
  dB = wp.min(0.05, gdotB * dt)

  geom_tpustate_inout[worldid, g, TPUST_EPSPA] = wp.clamp(epspA + sgnA * dA, 0.0, 0.60)
  geom_tpustate_inout[worldid, g, TPUST_EPSPB] = wp.clamp(epspB + sgnB * dB, 0.0, 0.60)

  # Permanent compression set tracked as telemetry only
  if cs > 1.0e-6 and sigB > 0.0 and dB > 0.0:
    perm_cap = wp.min(0.40, cs * 0.60)
    geom_tpustate_inout[worldid, g, TPUST_EPSPERM] = wp.min(
      perm_cap, geom_tpustate_inout[worldid, g, TPUST_EPSPERM] + cs * dB
    )


@wp.kernel
def _reset_tpustate_all_kernel(
  geom_tpu_in: wp.array3d[float],
  geom_tpustate_out: wp.array3d[float],
):
  worldid, g = wp.tid()
  wid_tpu = worldid % geom_tpu_in.shape[0]
  shore = geom_tpu_in[wid_tpu, g, TPU_SHORE]
  geom_tpustate_out[worldid, g, TPUST_MUB] = geom_tpu_in[wid_tpu, g, TPU_MUBI] if shore > 0.0 else 0.0
  geom_tpustate_out[worldid, g, TPUST_EPSPA] = 0.0
  geom_tpustate_out[worldid, g, TPUST_EPSPB] = 0.0
  geom_tpustate_out[worldid, g, TPUST_EPSPERM] = 0.0
  geom_tpustate_out[worldid, g, TPUST_WEAR] = 0.0
  geom_tpustate_out[worldid, g, TPUST_STRESSMAX] = 0.0
  geom_tpustate_out[worldid, g, TPUST_CLIPRATIO] = 0.0


@wp.kernel
def _reset_tpustate_masked_kernel(
  geom_tpu_in: wp.array3d[float],
  reset_in: wp.array[bool],
  geom_tpustate_out: wp.array3d[float],
):
  worldid, g = wp.tid()
  if not reset_in[worldid]:
    return
  wid_tpu = worldid % geom_tpu_in.shape[0]
  shore = geom_tpu_in[wid_tpu, g, TPU_SHORE]
  geom_tpustate_out[worldid, g, TPUST_MUB] = geom_tpu_in[wid_tpu, g, TPU_MUBI] if shore > 0.0 else 0.0
  geom_tpustate_out[worldid, g, TPUST_EPSPA] = 0.0
  geom_tpustate_out[worldid, g, TPUST_EPSPB] = 0.0
  geom_tpustate_out[worldid, g, TPUST_EPSPERM] = 0.0
  geom_tpustate_out[worldid, g, TPUST_WEAR] = 0.0
  geom_tpustate_out[worldid, g, TPUST_STRESSMAX] = 0.0
  geom_tpustate_out[worldid, g, TPUST_CLIPRATIO] = 0.0


@event_scope
def contact_param(m: Model, d: Data):
  """Adjust contact solref/solimp/solreffriction/friction for TPU geoms before make_constraint."""
  if not m.flg_tpu or d.naconmax == 0 or (m.opt.disableflags & int(DisableBit.CONTACT)):
    return

  d.tpu_con_cnt.zero_()
  wp.launch(
    _count_tpu_contacts_kernel,
    dim=d.naconmax,
    inputs=[
      m.geom_tpu,
      d.nacon,
      d.contact.geom,
      d.contact.worldid,
      d.contact.type,
      d.contact.dist,
      d.contact.includemargin,
    ],
    outputs=[d.tpu_con_cnt],
  )

  wp.launch(
    _tpu_contact_param_kernel,
    dim=d.naconmax,
    inputs=[
      m.opt.timestep,
      int(m.opt.integrator),
      int(m.opt.disableflags),
      int(m.opt.fricmix),
      m.geom_type,
      m.geom_bodyid,
      m.geom_aabb,
      m.geom_friction,
      m.geom_tpu,
      m.body_invweight0,
      d.nacon,
      d.contact.geom,
      d.contact.worldid,
      d.contact.type,
      d.contact.dist,
      d.contact.includemargin,
      d.geom_tpustate,
      d.tpu_con_cnt,
    ],
    outputs=[
      d.contact.friction,
      d.contact.solref,
      d.contact.solreffriction,
      d.contact.solimp,
    ],
  )


@event_scope
def step_state(m: Model, d: Data):
  """Advance TPU viscoplastic flow, Network B modulus evolution, Archard wear, and telemetry."""
  if not m.flg_tpu or m.ngeom == 0:
    return

  d.tpu_fn_acc.zero_()
  d.tpu_pen_max.zero_()
  d.tpu_wear_acc.zero_()
  d.tpu_con_cnt.zero_()
  d.tpu_clip_cnt.zero_()

  if d.naconmax > 0:
    wp.launch(
      _tpu_accumulate_contacts_kernel,
      dim=d.naconmax,
      inputs=[
        m.opt.timestep,
        int(m.opt.cone),
        int(m.opt.integrator),
        int(m.opt.disableflags),
        m.geom_bodyid,
        m.geom_tpu,
        m.body_rootid,
        d.nacon,
        d.contact.geom,
        d.contact.worldid,
        d.contact.type,
        d.contact.dim,
        d.contact.dist,
        d.contact.includemargin,
        d.contact.pos,
        d.contact.frame,
        d.contact.solref,
        d.contact.adhesion,
        d.contact.surfacevel,
        d.contact.efc_address,
        d.efc.force,
        d.subtree_com,
        d.cvel,
      ],
      outputs=[
        d.tpu_fn_acc,
        d.tpu_pen_max,
        d.tpu_wear_acc,
        d.tpu_con_cnt,
        d.tpu_clip_cnt,
      ],
    )

  wp.launch(
    _tpu_integrate_state_kernel,
    dim=(d.nworld, m.ngeom),
    inputs=[
      m.opt.timestep,
      m.geom_aabb,
      m.geom_tpu,
      d.tpu_fn_acc,
      d.tpu_pen_max,
      d.tpu_wear_acc,
      d.tpu_con_cnt,
      d.tpu_clip_cnt,
    ],
    outputs=[d.geom_tpustate],
  )


def reset_state(m: Model, d: Data, reset: Optional[wp.array] = None):
  """Reset TPU runtime state (all worlds or masked by reset)."""
  if m.ngeom == 0:
    return
  if reset is None:
    wp.launch(
      _reset_tpustate_all_kernel,
      dim=(d.nworld, m.ngeom),
      inputs=[m.geom_tpu],
      outputs=[d.geom_tpustate],
    )
  else:
    wp.launch(
      _reset_tpustate_masked_kernel,
      dim=(d.nworld, m.ngeom),
      inputs=[m.geom_tpu, reset],
      outputs=[d.geom_tpustate],
    )