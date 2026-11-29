# JulianVIO.jl

[![CI](https://github.com/rainerrodrigues/JulianVIO.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/rainerrodrigues/JulianVIO.jl/actions/workflows/ci.yml)

Native Julia visual-inertial odometry (VIO): a tightly-coupled **fixed-lag smoother** (sliding-window
factor graph) on `SO(3) × ℝ¹²`. It pairs on-manifold IMU preintegration with a visual front-end
that dispatches on the camera rig type.

```
IMU ─► SPSCRing ─► ImuDenoiser ─► PreintegratedIMU ─┐
                                                     ├─► SlidingWindowSmoother ─► NavState
Images ─► FrontEnd{Rig} ─► process_frame! ─► FeatureFrame ┘   (LM + Schur + marginalisation)
```

## Quick start

```julia
using JulianVIO

cam = MonoCam(458.0, 457.0, 367.0, 248.0; T_bc = T_cam_to_imu)   # 4×4 camera→IMU transform
fe  = FrontEnd(cam)
est = VIOEstimator(cam)            # gravity-aligns from the first 0.5 s of IMU (start at rest)

for s in imu_samples_up_to(t)  add_imu!(est, ImuSample(s.t, s.gyro, s.accel)) end
x = add_frame!(est, process_frame!(fe, t, img))   # NavState at time t
propagate(est, t_now)                             # high-rate pose between frames
```

Real-time, threaded (front-end and back-end on separate tasks, IMU through a lock-free ring):

```julia
pipe = VIOPipeline(cam; on_state = (t, x, health) -> health.ok && send_to_fc(x))
start!(pipe)
push_imu!(pipe, sample)            # from the IMU driver thread
push_frame!(pipe, t, img)          # stereo: push_frame!(pipe, t, left, right)
stop!(pipe)
```

Start Julia with several threads (`julia -t 4`).

A synthetic flight with ground truth, which needs no hardware:

```bash
julia --project=. -t 4 examples/simulated_flight.jl
```

## License

MIT, see [LICENSE](LICENSE).

## Components

| File | Contents |
| --- | --- |
| `src/lie.jl` | `so3_exp`/`so3_log`, right Jacobians, all ForwardDiff-safe at the identity |
| `src/types.jl` | `MonoCam`, `StereoCam`, `ThermalRGBCam`, `NavState` (+ `retract`/`local_coords`), `ImuSample`, `ImuNoise` |
| `src/buffers.jl` | Lock-free SPSC ring buffer |
| `src/denoise.jl` | Causal Hampel spike filter, Butterworth biquad, `ImuDenoiser` |
| `src/preintegration.jl` | Forster et al. preintegration with covariance and bias Jacobians; zero-allocation `integrate` |
| `src/frontend/` | Image pyramids, Shi-Tomasi, pyramidal KLT, forward-backward check, 8-point essential RANSAC, DLT triangulation, `process_frame!` per rig |
| `src/backend/` | Sliding window, robust (Huber) reprojection and IMU factors, Levenberg-Marquardt with landmark Schur complement, marginalisation of the oldest keyframe into a Gaussian prior |
| `src/invariants.jl` | `check_invariants` / `assert_invariants`: `RᵀR = I`, `det R = 1`, Σ ≻ 0, bounded speed and biases |
| `src/pipeline.jl` | `VIOEstimator` (synchronous) and `VIOPipeline` (threaded) |
| `src/sim.jl` | `JulianVIO.Simulation`: analytic trajectories, IMU, landmark field, features, rendered images |

### Camera rigs (multiple dispatch)

- `process_frame!(fe::FrontEnd{<:MonoCam}, t, img)`: KLT tracks with RANSAC outlier rejection.
- `process_frame!(fe::FrontEnd{<:StereoCam}, t, left, right)`: temporal KLT on the left image, KLT
  into the right image with an epipolar check. This gives metric depth from the first keyframe.
- `process_frame!(fe::FrontEnd{<:ThermalRGBCam}, t, rgb, thermal)`: RGB tracked on intensity,
  thermal tracked on contrast-normalised gradient magnitude. When the RGB image is too dark, its
  tracks are dropped and odometry continues on thermal alone.

The back-end only consumes `FeatureFrame`s (`(id, camera index, pixel)`), so tracks from any other
detector can be fed in directly with `add_frame!` or `push_features!`.

### Optional extensions

- **KaosCleaner**: `clean_imu_log("imu.csv"; time="t", gyro=(...), accel=(...), resample="5ms")`
  cleans a recorded log offline (Hampel outliers → time-aware interpolation → resampling) and
  returns `ImuSample`s.
- **SpatialRender**: `render_scene(est; ground_truth)` builds a scene with the trajectory, keyframe
  frustums and landmarks; `visualize(est)` opens a viewer.

## Accuracy and speed (synthetic, `test/` and `examples/`)

Results on a 20 s figure-of-eight flight with a 200 Hz IMU, a 20 Hz monocular camera, 0.5 px
feature noise and biased, noisy IMU:

- Position error stays within 0.05–0.27 m (IMU dead reckoning drifts more than 10 m in 10 s).
- About 9 ms per frame and 32 ms per keyframe on the back-end (4 threads), so it is real-time at 20 Hz.

## Design notes and limitations

- **No LieGroups.jl/Manopt.jl dependency.** SO(3) is implemented directly on StaticArrays, and the
  solver is a custom Levenberg-Marquardt with a Schur complement. This keeps the inner loops
  allocation-free. Jacobians come from ForwardDiff on tangent-space perturbations.
- **Runtime checks only.** Invariants are checked at runtime in Julia (every published state has
  `est.health`). VeriJul (a Verilator HDL testbench framework) does not fit this role.
- **Pinhole only.** Cameras use the pinhole model, so undistort images first.
- **Initialisation** needs either an `initial_state` or a static start (gravity alignment). There is
  no visual-inertial SfM initialiser for a moving monocular start yet.
- **Marginalisation** follows the VINS-Mono approach: the oldest keyframe and the landmarks it
  observes are marginalised. First-estimate Jacobians are not enforced.
- **No loop closure.** This is odometry, so drift in yaw and position is unbounded over long runs.
