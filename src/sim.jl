"""
    VisualInertialOdometry.Simulation

Synthetic UAV datasets with exact ground truth: an analytic trajectory, IMU
measurements derived from it (with noise and bias), a landmark field, and
either feature observations or rendered images. Used by the test-suite and
handy for tuning.
"""
module Simulation

using ..VisualInertialOdometry
using ..VisualInertialOdometry: GRAVITY, vee, rotx, roty, rotz, make_pose, world_to_camera, project, cameras,
                   distorted_pixel
using StaticArrays, LinearAlgebra, Random, ForwardDiff

export Trajectory, figure_eight, true_state, imu_truth, simulate_imu, cylinder_landmarks,
       simulate_features, render_image, forward_camera, SimDataset, make_dataset

"""
    Trajectory(pos, rot)

Smooth analytic motion: `pos(t)` (world position) and `rot(t)` (body →
world rotation), both differentiable with ForwardDiff.
"""
struct Trajectory{P,R}
    pos::P
    rot::R
end

"""
    figure_eight(; scale=3.0, speed=0.4, height=1.5)

A UAV-like figure-of-eight with gentle roll, pitch and yaw oscillations.
"""
function figure_eight(; scale::Real=3.0, speed::Real=0.4, height::Real=1.5)
    pos(t) = SVector(scale * sin(speed * t), scale * sin(2speed * t) / 2,
                     height + 0.3 * sin(0.5 * t))
    rot(t) = rotz(0.3 * sin(0.3 * t)) * roty(0.1 * cos(0.6 * t)) * rotx(0.1 * sin(0.7 * t))
    return Trajectory(pos, rot)
end

"Ground-truth `NavState` at time `t` with the given biases."
function true_state(traj::Trajectory, t::Real; bg=zero(SVector{3,Float64}), ba=zero(SVector{3,Float64}))
    v = ForwardDiff.derivative(traj.pos, float(t))
    return NavState(SMatrix{3,3,Float64,9}(traj.rot(t)), SVector{3,Float64}(traj.pos(t)),
                    SVector{3,Float64}(v), SVector{3,Float64}(bg), SVector{3,Float64}(ba))
end

"Noise-free body angular rate and specific force at time `t`."
function imu_truth(traj::Trajectory, t::Real)
    t = float(t)
    R = traj.rot(t)
    Ṙ = ForwardDiff.derivative(traj.rot, t)
    ω = vee(R' * Ṙ)
    a_w = ForwardDiff.derivative(s -> ForwardDiff.derivative(traj.pos, s), t)
    return SVector{3,Float64}(ω), SVector{3,Float64}(R' * (a_w - GRAVITY))
end

"""
    simulate_imu(traj, t0, t1; rate=200, noise=ImuNoise(), bg, ba, rng, spikes=0.0)

IMU samples on `[t0, t1]` with white noise from `noise` and constant biases.
A fraction `spikes` of samples gets a large impulse on one axis.
"""
function simulate_imu(traj::Trajectory, t0::Real, t1::Real; rate::Real=200, noise::ImuNoise=ImuNoise(),
                      bg=zero(SVector{3,Float64}), ba=zero(SVector{3,Float64}),
                      rng::AbstractRNG=Random.default_rng(), spikes::Real=0.0)
    dt = 1 / rate
    n = round(Int, (t1 - t0) * rate)
    out = Vector{ImuSample{Float64}}(undef, n + 1)
    σg = noise.σ_g / sqrt(dt)
    σa = noise.σ_a / sqrt(dt)
    for k in 0:n
        t = t0 + k * dt
        ω, f = imu_truth(traj, t)
        g = ω + bg + σg * randn(rng, SVector{3,Float64})
        a = f + ba + σa * randn(rng, SVector{3,Float64})
        if rand(rng) < spikes
            ax = rand(rng, 1:3)
            a = setindex(a, a[ax] + 50 * (rand(rng) - 0.5) + 30, ax)
        end
        out[k+1] = ImuSample{Float64}(t, g, a)
    end
    return out
end

"""
    cylinder_landmarks(n; radius=8.0, zmin=-1.0, zmax=4.0, rng)

`n` points on a cylinder around the origin: walls surrounding the flight area.
"""
function cylinder_landmarks(n::Int; radius::Real=8.0, zmin::Real=-1.0, zmax::Real=4.0,
                            rng::AbstractRNG=Random.default_rng())
    return [begin
                θ = 2π * rand(rng)
                r = radius * (1 + 0.1 * (rand(rng) - 0.5))
                SVector(r * cos(θ), r * sin(θ), zmin + (zmax - zmin) * rand(rng))
            end for _ in 1:n]
end

"""
    forward_camera(; f=400.0, width=640, height=480, offset=(0.05, 0, 0), dist=(0, 0, 0, 0))

Pinhole camera looking along the body +x axis (camera z = body x,
camera x = -body y, camera y = -body z).
"""
function forward_camera(; f::Real=400.0, width::Int=640, height::Int=480, offset=(0.05, 0.0, 0.0),
                        dist=(0, 0, 0, 0))
    R_bc = SMatrix{3,3,Float64,9}(0, -1, 0, 0, 0, -1, 1, 0, 0)
    return MonoCam(f, f, (width - 1) / 2, (height - 1) / 2; T_bc=make_pose(R_bc, SVector{3,Float64}(offset)), dist)
end

"""
    simulate_features(traj, rig, landmarks, times; σ_px=0.5, width=640, height=480, rng)

A `FeatureFrame` per time with every landmark visible in each camera of
`rig` (landmark index = feature id), corrupted by pixel noise `σ_px`.
"""
function simulate_features(traj::Trajectory, rig, landmarks, times; σ_px::Real=0.5,
                           width::Int=640, height::Int=480, rng::AbstractRNG=Random.default_rng(),
                           max_depth::Real=30.0)
    cams = cameras(rig)
    frames = FeatureFrame[]
    for t in times
        x = true_state(traj, t)
        obs = FeatureObs[]
        for (c, cam) in enumerate(cams), (id, P) in enumerate(landmarks)
            Pc = world_to_camera(cam, x.R, x.p, P)
            0.3 < Pc[3] < max_depth || continue
            uv = project(cam, Pc) + σ_px * randn(rng, SVector{2,Float64})
            (5 <= uv[1] <= width - 6 && 5 <= uv[2] <= height - 6) || continue
            push!(obs, FeatureObs(id, c, uv))
        end
        push!(frames, FeatureFrame(Float64(t), obs))
    end
    return frames
end

"""
    render_image(cam, x, landmarks; width=640, height=480, blob=2.0, seed=0)

Render the landmarks as Gaussian blobs of varying brightness on a dark
background: a textured image for exercising the visual front-end. The
camera's lens distortion is applied, as a real sensor would.
"""
function render_image(cam::MonoCam, x::NavState, landmarks; width::Int=640, height::Int=480,
                      blob::Real=2.0, seed::Integer=0)
    img = fill(0.1f0, height, width)
    r = ceil(Int, 3blob)
    for (id, P) in enumerate(landmarks)
        Pc = world_to_camera(cam, x.R, x.p, P)
        0.3 < Pc[3] < 30 || continue
        uv = distorted_pixel(cam, SVector(Pc[1] / Pc[3], Pc[2] / Pc[3]))
        amp = Float32(0.4 + 0.5 * ((id * 7919 + seed) % 97) / 97)
        s = blob * clamp(4 / Pc[3], 0.7, 2.0)
        u0, v0 = round(Int, uv[1]), round(Int, uv[2])
        for dv in -r:r, du in -r:r
            u, v = u0 + du, v0 + dv
            (0 <= u < width && 0 <= v < height) || continue
            d² = (u - uv[1])^2 + (v - uv[2])^2
            img[v+1, u+1] += amp * exp(-d² / (2s^2))
        end
    end
    return clamp.(img, 0f0, 1f0)
end

"""
    SimDataset

Synthetic run: `imu` samples, feature `frames`, ground truth `gt(t)`, the
`landmarks`, the `rig`, and the true biases.
"""
struct SimDataset{R,T}
    rig::R
    traj::T
    imu::Vector{ImuSample{Float64}}
    frames::Vector{FeatureFrame}
    landmarks::Vector{SVector{3,Float64}}
    bg::SVector{3,Float64}
    ba::SVector{3,Float64}
end

"Ground-truth state at time `t` (with the dataset's biases)."
(d::SimDataset)(t::Real) = true_state(d.traj, t; bg=d.bg, ba=d.ba)

"""
    make_dataset(; rig=forward_camera(), duration=10.0, imu_rate=200, cam_rate=20,
                 n_landmarks=1500, σ_px=0.5, noise=ImuNoise(), bg, ba, seed=1)

Build a complete synthetic run along [`figure_eight`](@ref). Camera times are
multiples of the IMU period so frames land exactly on IMU samples.
"""
function make_dataset(; rig=forward_camera(), traj=figure_eight(), duration::Real=10.0,
                      imu_rate::Int=200, cam_rate::Int=20, n_landmarks::Int=1500, σ_px::Real=0.5,
                      noise::ImuNoise=ImuNoise(), bg=SVector(0.004, -0.003, 0.002),
                      ba=SVector(0.05, -0.04, 0.03), seed::Integer=1, spikes::Real=0.0)
    imu_rate % cam_rate == 0 || throw(ArgumentError("cam_rate must divide imu_rate"))
    rng = Random.Xoshiro(seed)
    imu = simulate_imu(traj, 0.0, duration; rate=imu_rate, noise, bg, ba, rng, spikes)
    lms = cylinder_landmarks(n_landmarks; rng)
    times = range(0.0, duration; step=1 / cam_rate)
    frames = simulate_features(traj, rig, lms, times; σ_px, rng)
    return SimDataset(rig, traj, imu, frames, lms, SVector{3,Float64}(bg), SVector{3,Float64}(ba))
end

end # module Simulation
