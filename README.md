# VisualInertialOdometry.jl

[![CI](https://github.com/rainerrodrigues/VisualInertialOdometry.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/rainerrodrigues/VisualInertialOdometry.jl/actions/workflows/ci.yml)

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
using VisualInertialOdometry

cam = MonoCam(458.0, 457.0, 367.0, 248.0; T_bc = T_cam_to_imu,  # 4×4 camera→IMU transform
              dist = (k1, k2, p1, p2))                          # radial-tangential, optional
fe  = FrontEnd(cam)
est = VIOEstimator(cam)            # gravity-aligns from the first 0.5 s of IMU (start at rest)

for s in imu_samples_up_to(t)  add_imu!(est, ImuSample(s.t, s.gyro, s.accel)) end
hint = gyro_rotation(imu, t_prev, t)                            # optional: seeds KLT
x = add_frame!(est, process_frame!(fe, t, img; rotation_hint = hint))   # NavState at time t
propagate(est, t_now)                             # high-rate pose between frames
```

EuRoC data and evaluation:

```julia
cam  = read_euroc_camera_model("mav0/cam0/sensor.yaml")
imu  = read_euroc_imu("mav0/imu0/data.csv")
gt   = read_euroc_groundtruth("mav0/state_groundtruth_estimate0/data.csv")
times, files = read_euroc_camera("mav0/cam0")   # load images with FileIO / ImageIO
# … run the estimator …
absolute_trajectory_error(trajectory(est), gt)  # ATE after yaw+translation alignment
relative_pose_error(trajectory(est), gt; delta = 1.0)
write_tum("estimate.txt", trajectory(est))       # for evo / rpg_trajectory_evaluation
```

Real-time, threaded (front-end and back-end on separate tasks, IMU through a lock-free ring):

```julia
pipe = VIOPipeline(cam; on_state = (t, x, health) -> health.ok && send_to_fc(x))
start!(pipe)
push_imu!(pipe, sample)            # from the IMU driver thread
push_frame!(pipe, t, img)          # stereo: push_frame!(pipe, t, left, right)
stop!(pipe)
```

Start Julia with several threads (`julia -t 4`). The pipeline integrates the gyro as samples
arrive and gives the front-end a rotation hint for every frame automatically.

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
| `src/types.jl`, `src/camera.jl` | `MonoCam` (pinhole + radial-tangential distortion), `StereoCam`, `ThermalRGBCam`, `NavState` (+ `retract`/`local_coords`), `ImuSample`, `ImuNoise`, projection and Newton undistortion |
| `src/buffers.jl` | Lock-free SPSC ring buffer |
| `src/denoise.jl` | Causal Hampel spike filter, Butterworth biquad, `ImuDenoiser` |
| `src/preintegration.jl` | Forster et al. preintegration with covariance and bias Jacobians; zero-allocation `integrate` |
| `src/frontend/` | Reused image pyramids, O(1)-per-pixel Shi-Tomasi, pyramidal KLT with gyro-predicted seeds, forward-backward check, adaptive 8-point essential RANSAC, DLT triangulation, `process_frame!` per rig |
| `src/backend/` | Sliding window, robust (Huber) reprojection factors with analytic Jacobians, IMU factors, Levenberg-Marquardt with landmark Schur complement in reused workspaces, marginalisation of the oldest keyframe into a Gaussian prior, rotation-compensated keyframe selection |
| `src/invariants.jl` | `check_invariants` / `assert_invariants`: `RᵀR = I`, `det R = 1`, Σ ≻ 0, bounded speed and biases |
| `src/pipeline.jl` | `VIOEstimator` (synchronous, optional bounded trajectory) and `VIOPipeline` (threaded, gyro rotation hints) |
| `src/evaluate.jl` | Trajectory alignment (yaw+translation or SE(3)), ATE and RPE |
| `src/io.jl` | EuRoC/ASL readers (IMU, ground truth, camera list, `sensor.yaml`), TUM trajectory read/write |
| `src/sim.jl` | `VisualInertialOdometry.Simulation`: analytic trajectories, IMU, landmark field, features, rendered images |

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

Results on a 20 s figure-of-eight flight with a 200 Hz IMU, a 20 Hz monocular camera (640×480),
0.5 px feature noise and biased, noisy IMU (4 threads):

| | Per frame | Allocated per frame |
| --- | --- | --- |
| Back-end (estimator) | 2.0–2.6 ms | 0.3 MB |
| Front-end (KLT + detection) | 2.6–2.9 ms | 25 kB |
| Time to first estimate (after `using`) | about 1.5 s including Julia startup | |

The position RMSE is 0.11 m over the 20 s. IMU dead reckoning on the same data drifts more than
10 m in 10 s.

## Design notes and limitations

- **No LieGroups.jl/Manopt.jl dependency.** SO(3) is implemented directly on StaticArrays, and the
  solver is a custom Levenberg-Marquardt with a Schur complement. This keeps the inner loops
  allocation-free. Reprojection Jacobians are analytic; the IMU factor Jacobian comes from
  ForwardDiff on tangent-space perturbations. Both are checked against ForwardDiff in the tests.
- **Runtime checks only.** Invariants are checked at runtime in Julia (every published state has
  `est.health`). VeriJul (a Verilator HDL testbench framework) does not fit this role.
- **Camera models.** Pinhole with radial-tangential distortion is supported; fisheye
  (equidistant) lenses are not yet.
- **Initialisation** needs either an `initial_state` or a static start (gravity alignment). There is
  no visual-inertial SfM initialiser for a moving monocular start yet.
- **Marginalisation** follows the VINS-Mono approach: the oldest keyframe and the landmarks it
  observes are marginalised. First-estimate Jacobians are not enforced.
- **No loop closure.** This is odometry, so drift in yaw and position is unbounded over long runs.
