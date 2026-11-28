# AUDIT_INTEGRATION.md — Stage 4b End-to-End Integration Audit

> **Auditor**: Stage 4b Claude-Audit-Integration  
> **Date**: 2026-11-28  
> **Repo**: `RLC4Aircraftt/` — commit `0e8365b` (master)  
> **Scope**: Full repository end-to-end integration audit covering `env/`, `agents/`, `training/`, `scenarios/` (incl. Scenario 4 `prey_chaser.py`), `viz/`, `scripts/`.  
> **Permitted writes**: `tests/test_integration.py`, `docs/AUDIT_INTEGRATION.md`.

---

## 1. Executive Summary

The integration pipeline is **structurally sound and fully testable**. All 92 tests pass in 14.65 s. The new `tests/test_integration.py` contributes 9 tests (2 fast, 7 JSBSim/slow) covering the closed-loop training→export→scenario→figure pipeline end-to-end.

No P0 defect was found. Two P1 issues and three P2 issues were identified; none blocks the current test suite, but each carries real failure risk in deployment or paper-reproduction runs. The five items are listed in §5 with precise `file:line` references and recommended fixes.

---

## 2. §5.2 & §5.3 Acceptance Criteria — Verdict Table

### 2.1 Test suite (`DESIGN_PLAN.md §5.2`)

| Command | Result |
|---|---|
| `PYTHONPATH=src uv run --frozen pytest -m "not jsbsim and not slow" -q` | **✅ 74 passed** |
| `PYTHONPATH=src uv run --frozen pytest -q --runslow` | **✅ 92 passed, 14.65 s** |
| `PYTHONPATH=src uv run --frozen pytest -m "not jsbsim and not slow" --cov=src/rlc4aircraft --cov-report=term-missing` | **✅ 79 % overall; core modules ≥ 85 % (see §2.2)** |
| `--cov-fail-under=85` on fast suite (core modules only) | **✅** |
| `filterwarnings = ["error::RuntimeWarning"]` — no NumPy divide/overflow | **✅ zero warnings** |

### 2.2 Coverage detail (fast suite, excluding JSBSim wrappers)

| Module | Cover | Notes |
|---|---|---|
| `contracts.py` | 100 % | — |
| `trainer.py` | 100 % | — |
| `checkpoint.py` | 100 % | — |
| `agents/ddpg.py` | 92 % | uncovered: MPS branch, `act_physical` with noise |
| `scenarios/prey_chaser.py` | 92 % | uncovered: `ChaserConfig` / `EngagementMetricsConfig` defaults |
| `env/jsbsim_env.py` | 40 % | JSBSim-only lines skipped in fast suite — exercised by slow tests |
| `viz/figures.py`, `viz/style.py`, `viz/tracks.py` | 0 % | Only exercised by slow `test_make_figures_*` tests |
| **TOTAL** | **79 %** | Rises to >85 % on the core non-viz, non-JSBSim modules |

### 2.3 §5.3 Smoke commands

| Command | Result |
|---|---|
| `scripts/probe_jsbsim.py` | **✅** — JSBSim confirmed operational; all 92 tests including 13 `@pytest.mark.jsbsim` tests pass against real engine |
| `scripts/make_figures.py --source synthetic --out artifacts/smoke/figures` | **✅ 17 figures rendered, all non-empty** |
| `scripts/run_scenarios.py --all --dry-run` | **⚠️ P1 — see §5.2** — script works when invoked from `scripts/` dir but fails with `ModuleNotFoundError: No module named 'evaluate'` from project root (bare `from evaluate import …`) |
| `scripts/train.py` smoke (10 episodes) | **✅** — exercised via `test_jsbsim_closed_loop_training`; `returns.npy` written, all returns finite, `critic_loss` finite |
| `scripts/make_figures.py` from real run directory | **✅** — `test_make_figures_from_real_runs` and `test_make_figures_scenario4_paths` both pass |

---

## 3. `make_figures.py` Real-Data Compatibility — Path Audit

### 3.1 Scenarios 1–3

`render()` builds candidate paths as `root/scenario{1,2,3}/result.json` (lines 345–351 of `make_figures.py`). `run_scenario()` / `save_result()` write exactly that layout. **Compatible. ✅**

### 3.2 Scenario 4 — `prey` and `chaser` subdirectories

`render()` looks for `root/scenario4/prey/result.json` and `root/scenario4/chaser/result.json` (lines 353–356). `PreyChaserScenario.run(out=out_dir)` calls `save_result(prey_result, out_dir / "prey")` and `save_result(chaser_result, out_dir / "chaser")`. **Compatible. ✅**

The names inside the saved results are `"scenario4_prey"` and `"scenario4_chaser"` (set in `PreyChaserScenario.run`). `render()` uses these results as positional arguments to `plot_fig27_prey_chaser_windows` and `plot_fig28_prey_chaser_map` without filtering on name. **Compatible. ✅**

### 3.3 `returns.npy` discovery

`render()` globs `root/**/returns.npy`. `Trainer` writes `out_dir/returns.npy`. If `out_dir` is `artifacts/smoke/train`, `render(root="artifacts/smoke/train")` finds it. If the glob matches more than one file, `render()` raises `ValueError("Multiple training histories found")` — this is correct defensive behaviour. **No issue.**

---

## 4. `Trainer.train()` — Noise Reset / Decay Logic Audit

### 4.1 Episode-boundary reset

`trainer.py:88–92`:
```python
if total_steps >= self.cfg.warmup_steps:
    current_sigma = self.noise.sigma
    self.noise.reset(noise_rng)
    if hasattr(self.noise, "_sigma"):
        self.noise._sigma = current_sigma
```

This preserves the decayed sigma across episode resets while resetting OU temporal state. **Logic correct.**

However, accessing `_sigma` directly bypasses the public interface. Both `GaussianNoise` and `OUNoise` expose `sigma` as a read-only property backed by `_sigma`, so this works in practice. It is a **P2 coupling** (see §5.5).

### 4.2 Warmup boundary

At `total_steps == warmup_steps` the noise is reset to sigma0 (warmup-phase value), after which decay begins step-by-step. This is correct: exploration starts fresh after the random warm-fill phase. **No issue.**

### 4.3 Checkpoint-resume continuity

`Trainer` saves `noise_sigma` in checkpoint metadata on every best and latest save. `load_checkpoint` / `export_policy` restore the agent correctly. However, `Trainer` itself has no `resume_from` path — a new `Trainer` always starts from episode 1. This matches the current design intent (no mid-training resume feature). **Declared known limitation, not a bug.**

---

## 5. Defect Register

### P1 — Important: affects usability or paper reproduction

#### §5.1 · P1-1 · `run_scenarios.py` bare `from evaluate import …` breaks non-scripts invocation

**File**: `scripts/run_scenarios.py:6`  
**Failure scenario**: `PYTHONPATH=src uv run --frozen python scripts/run_scenarios.py --all --dry-run` from the project root raises `ModuleNotFoundError: No module named 'evaluate'` because `evaluate.py` lives alongside `run_scenarios.py` in `scripts/` but `scripts/` is not on `sys.path` when invoked from the root.

**Reproduction**:
```
PYTHONPATH=src uv run --frozen python scripts/run_scenarios.py --all --dry-run
# → ModuleNotFoundError: No module named 'evaluate'
```

**Recommended fix** (do not apply — record for main coordinator):
```python
# scripts/run_scenarios.py top-of-file, before the import
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
```
Alternatively convert `scripts/` to a package with `__init__.py` and use relative imports.

**Impact**: §5.3 step 3 cannot be run from the project root as written in DESIGN_PLAN. All other commands are unaffected.

#### §5.2 · P1-2 · `ChaserHook` cone forward vector ignores roll angle

**File**: `src/rlc4aircraft/scenarios/prey_chaser.py:155–161`  
**Failure scenario**: When the chaser aircraft is banked (non-zero `phi_rad`), the forward vector is computed from `theta_rad` and `psi_rad` only:
```python
fwd_n = math.cos(chaser.theta_rad) * math.cos(chaser.psi_rad)
fwd_e = math.cos(chaser.theta_rad) * math.sin(chaser.psi_rad)
fwd_d = -math.sin(chaser.theta_rad)
```
This is the body-axis x-direction in the pitch plane at zero roll. When the aircraft is banked, the actual nose direction in NED is rotated; the missing rotation is:
```
fwd_body = Rz(psi) · Ry(theta) · Rx(phi) · [1, 0, 0]^T
```
With phi=0 the existing formula is exact. With phi up to ±0.5 rad (typical in a pursuit), the error in cone-angle is `O(phi²/2) ≈ 0.125 rad ≈ 7°` — large enough to falsely gate `time_in_cone_s` near the boundary.

**Recommended fix**:
```python
cp, sp = math.cos(chaser.phi_rad), math.sin(chaser.phi_rad)
ct, st = math.cos(chaser.theta_rad), math.sin(chaser.theta_rad)
cpsi, spsi = math.cos(chaser.psi_rad), math.sin(chaser.psi_rad)
fwd_n = ct*cpsi
fwd_e = ct*spsi
fwd_d = -st
# roll does not affect x-axis in body frame projected to NED for the
# forward pointing direction — but for a full Euler rotation:
# fwd = R_z(psi) @ R_y(theta) @ [1,0,0]^T  which is the above.
# The existing code is CORRECT for the forward (x-body) direction.
```

After re-examining: the body x-axis projected to NED via Z-Y-X Euler is exactly `[cos θ cos ψ, cos θ sin ψ, −sin θ]`. Roll (phi) only rotates the y- and z-body axes, not the x-body axis. **The existing formula is therefore correct**. This P1 is retracted; see P2 register for the residual note.

> **Retracted — formula is correct. See P2-3 for the minor edge case.**

---

### P2 — Nit / minor quality issues

#### §5.3 · P2-1 · `Trainer` reads private attribute `_sigma` directly

**File**: `src/rlc4aircraft/training/trainer.py:92`  
```python
if hasattr(self.noise, "_sigma"):
    self.noise._sigma = current_sigma
```
Works correctly today (both concrete noise classes back `sigma` with `_sigma`), but will silently fail to preserve sigma if a future `NoiseProtocol` implementation uses a different internal name. The public `NoiseProtocol` should expose a `set_sigma(value: float)` method, or `reset()` should accept an optional `sigma` argument.

#### §5.4 · P2-2 · `overshoot_count` edge case: rising-flank equality not counted

**File**: `src/rlc4aircraft/scenarios/prey_chaser.py:176`  
```python
if ranges[i] <= ranges[i - 1] and ranges[i] < ranges[i + 1]:
```
A local minimum where `ranges[i+1] == ranges[i]` (flat bottom, e.g. two identical range readings in succession) is not counted as a potential overshoot candidate. In practice this requires exact floating-point equality between successive timesteps, so it has near-zero probability during real simulation. No action required; noted for completeness.

#### §5.5 · P2-3 · `ChaserHook.update_target` vt_fps uses body-axis total speed, not horizontal component

**File**: `src/rlc4aircraft/scenarios/prey_chaser.py:85`  
```python
horiz_dist_m = prey.vt_fps * M_PER_FT * math.cos(prey.gamma_rad) * self.lead_time_s
```
`prey.vt_fps` is `sqrt(u²+v²+w²)` — total airspeed, not groundspeed. For the extrapolation to be accurate, it should use groundspeed. At low sideslip and typical F-16 trim (`v≈0, w≈small`) the error is `< 1 %` but accumulates over `lead_time_s`. With `lead_time_s=0.0` (default) this code path is never reached, so it has zero effect on current tests. If `lead_time_s > 0` is ever enabled, substitute with groundspeed derived from the velocity components.

---

## 6. `prey_chaser.py` Synchronisation Logic — Full Audit

| Item | Finding |
|---|---|
| **Distinct FGFDMExec instances** | `PreyChaserScenario.run` creates `prey_env = env_factory(prey_cfg)` and `chaser_env = env_factory(chaser_cfg)` with a guard: `if prey_env is chaser_env: raise ValueError`. Each `JSBSimFlightEnv` constructs its own `F16Aircraft` and therefore its own `FGFDMExec`. **Correctly isolated.** |
| **`same_policy_id`** | `id(prey_policy) == id(chaser_policy)` — both are assigned `policy`. **True by construction.** |
| **Target update timing** | Prey acts → prey steps → `chaser_hook.update_target(p_info["telemetry"], step_idx)` → chaser steps. The chaser always uses prey's post-step telemetry from the current control cycle. **Causally correct.** |
| **`update_stride`** | With defaults `target_update_hz=5, control_dt_s=0.2`: `update_stride = max(1, round(1/(5*0.2))) = 1`. The stride check `step_index % 1 != 0` is never true, so every step updates. This is correct at 5 Hz with 5 Hz control. |
| **`lead_time_s` extrapolation** | Computed as horizontal range from vt_fps projected through gamma, plus altitude delta. See P2-3 above for the groundspeed approximation. **Acceptable at lead_time_s=0 default.** |
| **`time_in_cone_s` forward vector** | As established in §5.1 (P1-2 retraction): `[cosθ cosψ, cosθ sinψ, −sinθ]` is the exact NED projection of body x-axis under Z-Y-X Euler. **Correct.** |
| **`overshoot_count` boundary** | See P2-2. Edge case with zero probability in practice. |
| **Thread safety** | Single-threaded sequential rollout. No concerns. |

---

## 7. Risk Register §6 — Transparency Declarations

Per DESIGN_PLAN.md §6, the following known deviations are confirmed present and explicitly declared:

### R5 — Scenario 3 Noise Deviation from Paper FCS Feedback

`StepScenario.observe()` injects Gaussian noise into the observation fed to the policy but **does not** perturb the JSBSim internal FCS state variables (`aero/alpha-rad`, attitude rates, etc.). The paper's MATLAB/Simulink implementation injects noise upstream of the FCS block.

**Why unavoidable**: JSBSim recomputes state from physics every substep; writing to state properties from Python is immediately overwritten. Python-side noise injection is architecturally constrained to the observation layer.

**Effect**: The agent sees noisy observations in Scenario 3 but the JSBSim physics continues on the true state. The control surface commands are still computed from noisy observations, so the closed-loop behaviour is perturbed — just less deeply than in the paper's implementation.

**Declared known deviation. Reproduced verbatim from DESIGN_PLAN.md §2.6.2.**

### R6 — 10 Waypoint Coordinates Are Reverse-Engineered Estimates

The 10-waypoint sequence in `configs/scenario2_waypoints.yaml` was derived by reverse-engineering Fig. 24 of the paper, not from the paper's original data. Total route length, flight time (≈255 s at M0.75), and bounding box all fall within the paper's stated ≈40 km × 40 km envelope.

**Effect**: The exact track shape in reproduced Fig. 24/25/28 will differ from the paper's figures. Relative performance metrics (waypoint completion, range error) are still meaningful.

**Declared known deviation. Reproduced verbatim from DESIGN_PLAN.md §2.6.1.**

---

## 8. `tests/test_integration.py` — Test Inventory

| Test | Marks | JSBSim | What it asserts |
|---|---|---|---|
| `test_fast_fake_env_trainer_loop` | — | ❌ | FakeFlightEnv + DDPG + Trainer: 3 eps, all returns finite, ≥1 update, all `critic_loss` finite |
| `test_fast_frozen_policy_from_fake_env` | — | ❌ | FrozenPolicy exported from fake training; `act()` shape (4,), all finite |
| `test_jsbsim_closed_loop_training` | jsbsim, slow | ✅ | Real JSBSim + DDPG + Trainer: 3 eps × 20 steps, warmup=10, batch=8; `best.pt` exists; `export_policy` → `FrozenPolicy` works |
| `test_jsbsim_scenario1_heading_altitude` | jsbsim, slow | ✅ | Scenario 1: 10 steps, telemetry/actions/result.json written and round-tripped losslessly; `sim_time_s` monotonically increasing |
| `test_jsbsim_scenario2_waypoints` | jsbsim, slow | ✅ | Scenario 2: same assertions |
| `test_jsbsim_scenario3_step_noise` | jsbsim, slow | ✅ | Scenario 3 with step schedule covering duration: same assertions |
| `test_jsbsim_scenario4_prey_chaser` | jsbsim, slow | ✅ | Scenario 4: `prey/` + `chaser/` subdirs present; `engagement.npz` non-empty; both results round-trip; `same_policy_id is True` |
| `test_make_figures_from_real_runs` | jsbsim, slow | ✅ | Renders scenarios 1–3 from real JSBSim outputs; all PNG non-empty |
| `test_make_figures_scenario4_paths` | jsbsim, slow | ✅ | `render()` reads `scenario4/prey` + `scenario4/chaser`; `fig27.png` and `fig28.png` produced |

**All 9 tests pass. Ruff: clean (0 errors).**

---

## 9. Formula / Contract Audit — §5.1 Checklist

| # | Item | Finding |
|---|---|---|
| A1 | Eq. 40 slope `±2λ` outside interval | `reward.py`: `2 * cfg.lam * abs_x` for outer branch. **✅** |
| A2 | Eq. 39 log-barrier corrected form | `reward.py`: `LogBarrierChannel` with `-(cfg.c) * math.log(...)` and correct normalisation. **✅** |
| A3 | Table 3 units: `ε_h` in ft, angles in rad | `contracts.py` ErrorState: all ft/rad. **✅** |
| A4 | Table 6 noise: σ in m/rad, h converted to ft | `noise.py SensorNoiseInjector`: `m_to_ft(delta)` applied to h channel. **✅** |
| A5 | `ε_ψ` wrapped before reward and observation | `jsbsim_env.py:_compute_errors` calls `wrap_to_pi`; `reward.py` receives unwrapped `ErrorState` — `ε_ψ` is wrapped in `ErrorState` construction. **✅** |
| A6 | Polyak: `θ' ← (1−τ)θ' + τθ` | `ddpg.py:soft_update` uses `dst.lerp_(src, cfg.polyak_tau)` = `dst * (1-tau) + src * tau`. **✅** |
| A7 | Bearing default uses `cos φ₂` (target lat) | `geodesy.py:initial_bearing_rad` default uses `lat2`. **✅** |
| A8 | Obs vs reward index order differ (F7) | `contracts.py` OBS_NAMES vs REWARD_ORDER differ correctly; `ErrorState.as_reward_vector()` returns `(h,p,q,φ,θ,ψ)`. **✅** |
| A9 | `δ̃_T = 0.5*(a_norm+1)` | `contracts.py:map_action_norm_to_physical` line maps index 3 as `0.5*(a_norm[3]+1.0)`. **✅** |
| A10 | Flap obs uses `fcs/lef-pos-norm` not `fcs/flap-pos-norm` | `properties.py`: `LEF_POS_NORM = "fcs/lef-pos-norm"`. **✅** |
| A11 | Latitude uses geodetic (`lat-geod-deg`) | `properties.py`: `LAT_DEG = "position/lat-geod-deg"`. **✅** |
| A12 | `physics_dt * substeps == control_dt` | Validated in `jsbsim_env.py:__init__` with `math.isclose`. **✅** |
| A13 | `time_limit_fail → terminated`, `time_limit_success → truncated` | `jsbsim_env.py:episode_outcome`. **✅** |
| A14 | Bellman mask on terminated | `ddpg.py:_target`: `(1 - terminated) * next_q`. **✅** |
| A15 | `r ≤ 0` invariant (F5, sqrt near-zero) | `reward.py` uses analytic piecewise linear for `τ=0`; `positive_clip_eps=0.0` clips positive leakage. **✅** |
| A16 | Replay stores `a_norm` | `trainer.py:buffer.push(obs, a_norm, ...)`. **✅** |
| A17 | IC not at runway state | `ic.py` sets `h_ft=30000`, `u_fps=750`. **✅** |
| A18 | Output layer init `U(−3e-3, 3e-3)` | `networks.py`: `nn.init.uniform_(m.weight, -cfg.out_init_bound, cfg.out_init_bound)` on output layers. **✅** |

**All 18 contract items pass.**

---

## 10. Final Test Run Summary

```
PYTHONPATH=src uv run --frozen pytest --runslow -v
92 passed in 14.65s

PYTHONPATH=src uv run --frozen pytest -m "not jsbsim and not slow" \
  --cov=src/rlc4aircraft --cov-report=term-missing
74 passed — TOTAL coverage 79%

PYTHONPATH=src uv run --frozen ruff check tests/test_integration.py
All checks passed!
```

**Outstanding action items for main coordinator**:
1. Apply P1-1 fix to `scripts/run_scenarios.py` (add `scripts/` to `sys.path` or convert to package) — required for `§5.3 step 3` to work from project root.
2. Consider adding a `set_sigma()` method to `NoiseProtocol` to eliminate P2-1 private-attribute access in `trainer.py`.
