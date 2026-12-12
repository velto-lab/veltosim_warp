<h1>
  <img src="https://veltolab-zone.b-cdn.net/icon-kinematics.svg" alt="" width="28" height="28" />
  VeltoSim Warp (GPU Physics Backend)
</h1>

> **Status:** Verified on NVIDIA Blackwell (`RTX 5060 Ti 16 GB`, `sm_120`, CUDA `13.2`) and built on **MuJoCo Warp 4.1.0**. All `17/17` GPU verification tests (normal, boundary, and exceptional conditions) pass with `0` buffer overflows and exact `CUDA Graph == Eager` parity, sustaining **470k+ 50 Hz RL steps/s** (`4.70M` physics steps/s) across `4,096` parallel robots with full TPU physics switched on.

**VeltoSim Warp** is VeltoLab's GPU-accelerated simulation backend derived from **MuJoCo Warp**, built to run thousands of parallel robotics environments straight inside GPU VRAM with zero host–device transfers in the rollout loop. Rather than ditching custom elastomer physics during large-scale RL training and falling back to linear springs, VeltoSim Warp ports the full **TPU Three Network Model (TNM)**, confined bulk bottom-out barrier, Archard wear integration, and stress telemetry directly into native **NVIDIA Warp** CUDA kernels.

The diff against upstream is kept deliberately thin: every TPU GPU kernel lives inside a single self-contained module (`mujoco_warp/_src/tpu.py`) wired into the simulation step through just three hook points (`types.py`, `io.py`, and `forward.py`). That keeps the codebase easy to audit and makes pulling future upstream **MuJoCo Warp** updates straightforward.

<p align="center">
  <img width="800" src="https://veltolab-zone.b-cdn.net/veltosim_warp_dr_4x4.webp"
       alt="VeltoSim Warp 16-world GPU Shore A Domain Randomisation (35A-98A) in one CUDA Graph" />
  <br>
  <b>16 parallel worlds (Shore 35A–98A) stepped inside a single CUDA Graph</b> — live residual <code>mu_B / mu_Bi</code> (top bar) and normal stress (bottom bar) per tile.
</p>

## Dependency on VeltoSim (Core)

**VeltoSim Warp** is built as the paired GPU backend for **[VeltoSim](https://github.com/velto-lab/veltosim)** (our companion C/C++ engine based on MuJoCo `4.1.1`). Both repositories live in the same Python virtual environment and work together in four ways:

1. **MJCF compilation & material parameterisation:** MuJoCo Warp relies on the host `mujoco` library to parse MJCF XML files and compile `mjModel`. **VeltoSim** compiles custom XML attributes (`tpushore`, `tputhickness`, `tpucompset`, `tpucof`) into `mjModel.geom_tpu` `(ngeom, 20)` on the CPU, which `veltosim-warp` then uploads straight to the GPU (`m.geom_tpu`, with an optional per-world batch axis `(*, ngeom, 20)` for Domain Randomisation).
2. **Host–device state synchronisation:** Pulling GPU telemetry back into a standard `mjData` struct (`mjw.get_data_into`) or seeding GPU worlds from a CPU state (`mjw.put_data`) maps `d.geom_tpustate` `(nworld, ngeom, 7)` directly onto the matching `mjData.geom_tpustate` buffer provided by VeltoSim.
3. **`float64` reference oracle for parity checks:** Because VeltoSim Warp runs physics in `float32` for GPU throughput, **VeltoSim** acts as the double-precision reference oracle in our automated test suite (`N1`, `E2`), verifying that the CUDA kernels track the C++ constitutive equations to sub-micron accuracy.
4. **Graceful fallback on stock `mujoco-core`:** If VeltoSim Warp is ever run alongside stock upstream `mujoco-core`, `io.put_model()` spots that `geom_tpu` is missing, sets `m.flg_tpu = False`, and runs standard rigid-body GPU simulation without a hitch (with TPU kernels left inactive).

> **Python import namespace:** To stay drop-in compatible with existing Warp-based RL stacks, VeltoSim Warp keeps the `import mujoco_warp` module namespace. Always install it with `--no-deps` after installing **VeltoSim** so `pip` doesn't clobber your custom `veltosim-core` wheel with stock PyPI binaries.

---

## GPU Architecture & Pipeline Hooks

1. **Device marshalling & per-world DR (`types.py`, `io.py`):** `m.geom_tpu` carries a batchable leading dimension `(*, ngeom, 20)`, letting you randomise Shore A hardness and pad thickness per world via `mjw.put_model(mjm, batch_sizes={"geom_tpu": nworld})`. Runtime state `d.geom_tpustate` `(nworld, ngeom, 7)` and five scratch accumulators are pre-allocated on device and honour masked `mjw.reset_data(m, d, reset_mask)`.
2. **Pre-constraint contact parameterisation (`forward.py` → `tpu.contact_param`):** Runs right after collision detection and before `make_constraint`. A lightweight atomic pass counts active contacts per `(worldid, geomid)` across the flat `naconmax` contact buffer (`min_patch = 4`), followed by a contact-parallel kernel that updates `solref`, `solimp`, `solreffriction`, and `friction` in place.
3. **Post-step state integration (`forward.py` → `tpu.step_state`):** Runs at the tail end of `step` and `step2`. A contact-parallel kernel decodes normal forces (for both elliptic and pyramidal cones) and computes tangential slip speeds from `cvel` and `subtree_com`, atomically reducing normal load, maximum penetration, wear work, and clipping counts; a `(nworld, ngeom)` kernel then integrates viscoplastic flow, Network B softening, spring-back, and telemetry.

Every kernel launches on fixed static grid dimensions (`d.naconmax` and `(d.nworld, m.ngeom)`) with zero dynamic allocations or host synchronisations, so the entire 50 Hz RL step cycle can be captured straight inside **`wp.ScopedCapture()` (CUDA Graphs)**.

---

## Installation & Quick Start

Build and install **[VeltoSim](https://github.com/velto-lab/veltosim)** inside your virtual environment first, then install `warp-lang` and **VeltoSim Warp** with `--no-deps`:

```bash
source ~/sim/veltosim/.venv/bin/activate
pip install warp-lang
pip install -e . --no-deps
```

### Minimal GPU RL Rollout with CUDA Graph & Per-World Shore A DR

```python
import mujoco
import warp as wp
import mujoco_warp as mjw

wp.init()
m_cpu = mujoco.MjModel.from_xml_path("robot_tpu.xml")

nworld = 1024
with wp.ScopedDevice("cuda:0"):
    # Batch geom_tpu across worlds for runtime Shore A Domain Randomisation
    m_wp = mjw.put_model(m_cpu, batch_sizes={"geom_tpu": nworld})
    d_wp = mjw.make_data(m_cpu, nworld=nworld, nconmax=24, njmax=96)

    # Warm up kernel compilation prior to CUDA Graph capture
    mjw.step(m_wp, d_wp)
    mjw.reset_data(m_wp, d_wp)

    with wp.ScopedCapture() as capture:
        for _ in range(10):  # 10 x 2 ms = 50 Hz RL control step
            mjw.step(m_wp, d_wp)
    step_graph = capture.graph

    # Rollout step with zero CPU-GPU synchronisation
    wp.capture_launch(step_graph)

    # Zero-copy PyTorch tensor views for reward shaping:
    # wear   = wp.to_torch(d_wp.geom_tpustate)[:, sole_ids, 4]
    # stress = wp.to_torch(d_wp.geom_tpustate)[:, sole_ids, 5]
```

---

## Verification & GPU Benchmarks

All verification tests and throughput numbers below were measured on the same workstation (`24/24` combined CPU + GPU tests passing).

### Test Bench

| Parameter | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5060 Ti (`16,311 MiB` VRAM, Blackwell `sm_120`) |
| **Driver / CUDA** | Driver `595.112.07` / CUDA `13.2` |
| **CPU** | 13th Gen Intel Core i5-13400F |
| **OS / Python** | Linux `7.0.0-48-generic` (`x86_64`) / Python `3.14.4` |
| **Simulation Stack** | VeltoSim (`4.1.1` base) + VeltoSim Warp (`4.1.0` base) + `warp-lang 1.20.1` |

---

### 1. Normal Conditions (`4/4 PASS`)

| ID | Scenario | Acceptance Criterion | Measured Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **N1** | CPU VeltoSim vs GPU Warp parity (inclined ramp) | `max \|Δqpos\| < 5e-3 m`, `ΔWear < 2%` | `max \|Δqpos\| = 9.47e-07 m`, `ΔWear = 0.00%` | `PASS` |
| **N2** | Batch invariance across 64 parallel worlds | Inter-world spread `< 1e-6` | 64 worlds: `spread q = 6.0e-08`, `state = 6.3e-18` | `PASS` |
| **N3** | CUDA Graph vs Eager execution parity (64 worlds) | Trajectory & state match `< 1e-5` | `Graph == Eager` (`Δq = 0.0e+00`, `Δstate = 0.0e+00`) | `PASS` |
| **N4** | Per-world Shore A Domain Randomisation (`50A` vs `95A`) | `50A` compresses deeper with lower peak $\sigma_{\max}$ in one batch | `50A: z = 4.97 mm, σ = 50.2 kPa` \| `95A: z = 8.59 mm, σ = 149.6 kPa` | `PASS` |

---

### 2. Boundary Conditions (`7/7 PASS`)

| ID | Scenario | Acceptance Criterion | Measured Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **B1** | Shore A hardness extremes (`35A` vs `98A`) | Finite states, `35A` softer without floor tunnelling | `35A (E = 1.91 MPa, z = 2.49 mm)` < `98A (E = 154.4 MPa, z = 9.40 mm)` | `PASS` |
| **B2** | Heavy compression (`> 70%`) & bulk barrier $\kappa$ | `max_pen < 1.25·H0`, `EPSPA <= 0.60`, $\mu_B \ge \mu_{Bf}$ | `max_pen = 27.77 mm` (`H0 = 24 mm`), `EPSPA = 0.454`, $\mu_B/\mu_{Bf} = 1.02$ | `PASS` |
| **B3** | Friction extremes (`0.001` / DR `0.35` / `2.0`) | Monotonic slide distance, full grip at `2.0` | `x: low = 0.29 m > DR = 0.16 m >> grip = 0.005 m` | `PASS` |
| **B4** | Compression set bounds (`0.0` vs `0.95`) | `EPSPERM = 0` at `0.0`; capped `<= 0.40` at `0.95` | `cs = 0: EPSPERM = 0` \| `cs = 0.95: EPSPERM = 0.1047 (<= 0.40)` | `PASS` |
| **B5** | Stability clipping detector (`CLIPRATIO`) | `Euler 95A/2 ms = 100%`, `discrete 95A/2 ms = 0%` | `Euler(40A/0.5 ms) = 0%`, `Euler(95A/2 ms) = 100%`, `discrete(95A/2 ms) = 0%` | `PASS` |
| **B6** | Masked `reset_data` edge cases | Exact behaviour for `all-False`, single world, & `all-True` | `all-False` / world `#3` / `all-True` exact | `PASS` |
| **B7** | Swing-phase viscoelastic spring-back | Exact $\exp(-t/0.25)$ decay with $\Delta\mu_B = 0$ | `ratio = 0.4493` (theor. `0.4493`), `ΔmuB = 0.0` | `PASS` |

---

### 3. Exceptional Conditions (`6/6 PASS`)

| ID | Scenario | Acceptance Criterion | Measured Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **E1** | Scene with no TPU geoms | `flg_tpu = False`, TPU kernels skipped | `flg_tpu = False`, `tpustate = 0` | `PASS` |
| **E2** | Paired TPU-to-TPU contact (`60A` vs `85A`) | Series stiffness combination, CPU parity `< 2e-3` | `Δqpos = 6.15e-05 m`, $\sigma_{\text{top}} = 5.8\text{ kPa}$ | `PASS` |
| **E3** | Disabled contacts (`DisableBit.CONTACT`) | Safe bypass, zero stress & wear | `z = -0.030 m`, $\sigma = 0$, `wear = 0` | `PASS` |
| **E4** | Mixed scene (rigid geom + TPU geom) | Rigid geom `solref` & `tpustate` untouched | `rigid solref[0] = 0.020`, `TPU solref[0] = -30374` | `PASS` |
| **E5** | Contact buffer overflow (`nacon > naconmax`) | No GPU out-of-bounds memory access or `NaN` | `nacon = 16 > naconmax = 4`: no OOB / `NaN` | `PASS` |
| **E6** | Zero-capacity contact buffer (`naconmax = 0`) | Clean early exit without empty kernel launches | `naconmax = 0`: safe early exit | `PASS` |

---

### 4. GPU Throughput Scaling (10-DoF Biped, TPU 70A/95A, `dt = 2.0 ms`, 50 Hz RL, CUDA Graph)

| Parallel Worlds (`nWorld`) | Phys Steps/s (TPU OFF) | Phys Steps/s (TPU ON) | RL 50 Hz Steps/s (TPU ON) | TPU Overhead | Total VRAM (`MiB`)* | Overflows |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `4,923` | **`4,195`** | **`419`** | `+17.4%` | `4,276` | `0` |
| **64** | `231,300` | **`190,483`** | **`19,048`** | `+21.4%` | `4,272` | `0` |
| **256** | `901,435` | **`681,322`** | **`68,132`** | `+32.3%` | `4,272` | `0` |
| **1,000** | `2,704,678` | **`2,232,446`** | **`223,245`** | `+21.2%` | `4,340` | `0` |
| **2,048** | `4,395,465` | **`3,534,626`** | **`353,463`** | `+24.4%` | `4,402` | `0` |
| **4,096** | `5,789,048` | **`4,650,204`** | **`465,020`** | `+24.5%` | `4,466` | `0` |

*\*Total GPU memory reported by `nvidia-smi` (includes `~4.1 GiB` of baseline desktop and background processes; the net simulation footprint at `4,096` worlds is `~320 MiB`). Over sustained 20,000-step runs at `4,096` worlds (`100%` SM utilisation), TPU overhead drops to **`+9.8%`**.*

---

### 5. Integrator Comparison at `dt = 2.0 ms` (Throughput vs Physical Fidelity)

| Integrator | `nWorld` | Phys Steps/s (TPU ON) | RL 50 Hz Steps/s (TPU ON) | TPU Overhead | `CLIPRATIO` (70A / 95A) | Physics Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`discrete`** | `1,000` | `2,051,664` | **`205,166`** | `+39.5%` | **`0% / 0%`** | Full TNM (no clipping) |
| **`discrete`** | `4,096` | `4,704,457` | **`470,446`** | `+22.0%` | **`0% / 0%`** | Full TNM (no clipping) |
| `implicitfast` | `1,000` | `2,636,911` | `263,691` | `+16.9%` | `0% / 100%` | Clipped at $\omega_{\max}$ |
| `implicitfast` | `4,096` | `4,912,434` | `491,243` | `+8.4%` | `0% / 100%` | Clipped at $\omega_{\max}$ |
| `Euler` | `1,000` | `2,828,542` | `282,854` | `+6.0%` | `0% / 100%` | Clipped at $\omega_{\max}$ |
| `Euler` | `4,096` | `5,086,167` | `508,617` | `+7.3%` | `0% / 100%` | Clipped at $\omega_{\max}$ |

---

## Intended Use Cases

- **High-throughput GPU RL locomotion:** Collecting `13–28M` 50 Hz policy steps per minute on a single workstation GPU (`1,000`–`4,096` parallel robots) whilst keeping full nonlinear elastomer contact physics switched on.
- **Per-world material Domain Randomisation:** Training concurrently across distributions of Shore A hardness, sole thickness, and ground friction inside a single captured CUDA Graph.
- **Zero-copy PyTorch RL integration:** Reading `d.geom_tpustate` straight out of VRAM as GPU tensors via `wp.to_torch()` for Archard wear and peak stress reward penalties, with no CPU round-trips.

---

## Strengths & Trade-offs

**Strengths**
- **Full TNM fidelity at GPU speed:** At `4,096` worlds, `discrete + TPU` stays within `~7%` of `Euler + TPU` throughput whilst completely eliminating stiffness clipping (`0%` vs `100%` on `95A`).
- **Lean VRAM footprint:** `4,096` 10-DoF robots take up only `~320 MiB` of extra VRAM, leaving plenty of memory headroom on 16 GB GPUs for PPO/SAC policies and rollout buffers.
- **Minimal upstream diff:** All custom physics sits cleanly in `tpu.py` behind three one-line hooks, keeping merges with future `mujoco_warp` releases painless.

**Trade-offs**
- **NVIDIA CUDA required for acceleration:** Warp's CPU backend is handy for local unit tests on macOS or laptops, but high-throughput rollouts need Linux and an NVIDIA GPU.
- **`float32` sensitivity at extreme bottom-out:** Past `70%` pad compression — where $m = 8$ and bulk modulus $\kappa$ steepen sharply — `float32` plastic strain can drift by `~3–5%` from the `float64` **VeltoSim** oracle (negligible during normal gait, where parity stays `< 0.01%`).
- **Paired compiler dependency:** Populating `mjModel.geom_tpu` from MJCF XML requires **VeltoSim** installed on the host.

---

## Operational Caveats

**Set `nconmax` and `njmax` explicitly in `make_data`.** The default buffer heuristics can easily trigger `nefc overflow` on multi-pad or multi-robot scenes. For a bipedal robot with two flat soles, start with `nconmax=24, njmax=96` and check that `d.overflow` stays at `0` throughout the rollout.

**Always call `.copy()` after `.numpy()` when debugging on `device="cpu"`.** On CPU devices, Warp's `.numpy()` hands back a zero-copy view into live buffers — any subsequent `mjw.reset_data()` will overwrite arrays you already read unless you copy them first.

**Use the open kernel module driver on RTX 50-series (Blackwell, `sm_120`) GPUs.** Install `nvidia-driver-*-open` (`570+`; verified on `595.112.07` under Linux `7.0` / Kubuntu `26.04`). Legacy proprietary drivers without `-open` won't support Blackwell cards.

**Always install with `pip install -e . --no-deps`.** Leaving off `--no-deps` lets `pip` pull stock `mujoco-core` from PyPI, which will quietly overwrite VeltoSim and disable the TPU compiler extensions.

---

## References

1. **Tüfekci, M. (2026).** *Experimental Characterization and Three Network Model-Based Finite Element Analysis of TPU-95A Lattice-Structured Airless Tires.* **Polymers.**
2. **Yahiaoui, M., Denape, J., Paris, J.-Y., Ural, A. G., Alcalà, N., & Martínez, F. J. (2014).** *Wear dynamics of a TPU/steel contact under reciprocal sliding.* **Wear.**
3. **Ahmadi, M., et al. (2025).** *Permanent Deformation of Thermoplastic Polyurethane in the Solid-State Rolling Process.* **Advances in Polymer Technology.**
4. **Aygül, E., et al. (2025).** *A framework for soft mechanism driven robots.* **Nature Communications.**

---

## Licence & Upstream Attribution

**VeltoSim Warp** is an independent GPU physics backend developed by **VeltoLab**, derived from **MuJoCo Warp** (Copyright DeepMind Technologies Limited / Newton Developers) and distributed under the **Apache License, Version 2.0**. All original `LICENSE` files, copyright notices, and attribution headers remain intact, and every modified file carries a prominent modification notice in line with Section 4(b) of the Apache 2.0 licence. *MuJoCo* is a trademark of DeepMind Technologies Limited; VeltoSim Warp is not affiliated with or endorsed by DeepMind or Google.
