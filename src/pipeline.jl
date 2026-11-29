# Estimator front door (synchronous) and the threaded real-time pipeline.

"""
    VIOEstimator(rig; noise=ImuNoise(), params=BackEndParams(), denoiser=ImuDenoiser(),
                 initial_state=nothing, init_window=0.5, trajectory_capacity=nothing)

Synchronous visual-inertial estimator. Feed IMU samples with [`add_imu!`](@ref)
and feature frames with [`add_frame!`](@ref), in time order (all IMU samples
up to a frame's timestamp before that frame).

Without `initial_state`, the first keyframe is gravity-aligned from the mean
accelerometer reading over the preceding `init_window` seconds (the vehicle
must be at rest), with yaw = 0 and the gyro bias set to the mean angular rate.
Pass `denoiser=nothing` to integrate raw samples. The estimate at every frame
is recorded in [`trajectory`](@ref); give `trajectory_capacity` to keep only
the newest that many (bounded memory on long flights).
"""
mutable struct VIOEstimator{R<:AbstractCameraRig,S<:SlidingWindowSmoother{R},D}
    backend::S
    denoiser::D
    queue::Vector{ImuSample{Float64}}
    pim::PreintegratedIMU{Float64}
    last_imu::Union{Nothing,ImuSample{Float64}}
    t_cursor::Float64
    initialized::Bool
    initial_state::Union{Nothing,NavState{Float64}}
    init_window::Float64
    last_kf_obs::Dict{Tuple{Int,Int},SVector{2,Float64}}
    latest::NavState{Float64}
    latest_t::Float64
    trajectory::Vector{Tuple{Float64,NavState{Float64}}}
    trajectory_capacity::Int
    limits::InvariantLimits
    health::InvariantReport
end

function VIOEstimator(rig::AbstractCameraRig; noise::ImuNoise=ImuNoise(),
                      params::BackEndParams=BackEndParams(), denoiser=ImuDenoiser(),
                      initial_state::Union{Nothing,NavState}=nothing, init_window::Real=0.5,
                      trajectory_capacity::Union{Nothing,Integer}=nothing,
                      limits::InvariantLimits=InvariantLimits())
    sw = SlidingWindowSmoother(rig, noise; params)
    x0 = something(initial_state, NavState())
    return VIOEstimator(sw, denoiser, ImuSample{Float64}[], PreintegratedIMU(x0), nothing, -Inf, false,
                        initial_state, Float64(init_window), Dict{Tuple{Int,Int},SVector{2,Float64}}(), x0, -Inf,
                        Tuple{Float64,NavState{Float64}}[],
                        trajectory_capacity === nothing ? typemax(Int) : Int(trajectory_capacity),
                        limits, InvariantReport(true, String[]))
end

"""
    add_imu!(est, s::ImuSample) -> Bool

Queue one IMU sample (after denoising). Returns `false` if it was rejected.
"""
function add_imu!(est::VIOEstimator, s::ImuSample)
    c = est.denoiser === nothing ? s : denoise!(est.denoiser, s)
    c === nothing && return false
    push!(est.queue, c)
    return true
end

"Timestamp of the newest queued IMU sample (`-Inf` if none)."
latest_imu_time(est::VIOEstimator) = isempty(est.queue) ? (est.last_imu === nothing ? -Inf : est.last_imu.t) : est.queue[end].t

"Integrate queued IMU samples into `est.pim` up to time `t`."
function integrate_until!(est::VIOEstimator, t::Float64)
    noise = est.backend.noise
    while !isempty(est.queue) && est.queue[1].t <= t
        s = popfirst!(est.queue)
        if est.last_imu !== nothing && s.t > est.t_cursor
            l = est.last_imu
            est.pim = integrate(est.pim, (l.gyro + s.gyro) / 2, (l.accel + s.accel) / 2,
                                s.t - est.t_cursor, noise)
        end
        est.t_cursor = max(est.t_cursor, s.t)
        est.last_imu = s
    end
    if est.last_imu !== nothing && t > est.t_cursor   # partial interval: zero-order hold
        est.pim = integrate(est.pim, est.last_imu.gyro, est.last_imu.accel, t - est.t_cursor, noise)
        est.t_cursor = t
    end
    return est.pim
end

function _initial_state(est::VIOEstimator, t::Float64)
    est.initial_state === nothing || return est.initial_state
    win = [s for s in est.queue if t - est.init_window <= s.t <= t]
    isempty(win) && return NavState()
    a = sum(s -> s.accel, win) / length(win)
    ω = sum(s -> s.gyro, win) / length(win)
    R = rot_from_two_vectors(a, SVector(0.0, 0.0, 1.0))
    bg = norm(ω) < 0.05 ? ω : zero(ω)     # treat as static only if barely rotating
    return NavState(R, zero(SVector{3,Float64}), zero(SVector{3,Float64}), bg, zero(SVector{3,Float64}))
end

"""
Keyframe test: enough time has passed, too few features are still tracked
since the last keyframe, or their mean parallax is large. Parallax is
rotation-compensated with the preintegrated rotation, so pure rotation (which
gives no depth information) does not trigger keyframes.
"""
function _is_keyframe(est::VIOEstimator, f::FeatureFrame)
    sw = est.backend
    P = sw.params
    kf = sw.kfs[end]
    f.t - kf.t >= P.kf_max_dt && return true
    ΔR = bias_corrected(est.pim, kf.state.bg, kf.state.ba)[1]    # R_kf_now (body)
    Rcs = map(c -> rotation_prediction(c, ΔR), sw.cams)
    n = 0
    par = 0.0
    for o in f.obs
        q = get(est.last_kf_obs, (o.id, o.cam), nothing)
        q === nothing && continue
        cam = sw.cams[o.cam]
        ray = Rcs[o.cam] * unproject(cam, q)
        ray[3] > 1e-6 || continue
        n += 1
        par += norm(o.uv - project(cam, ray))
    end
    n < P.kf_min_tracked && return true
    return par / n >= P.kf_parallax_px
end

_kf_obs(f::FeatureFrame) = Dict((o.id, o.cam) => o.uv for o in f.obs)

"""
    add_frame!(est, f::FeatureFrame) -> NavState

Process one feature frame: integrate IMU up to `f.t`, decide whether it is a
keyframe, and if so optimise the window. Returns the state estimate at `f.t`.
"""
function add_frame!(est::VIOEstimator, f::FeatureFrame)
    sw = est.backend
    if !est.initialized
        x0 = _initial_state(est, f.t)
        filter!(s -> s.t > f.t, est.queue)
        est.t_cursor = f.t
        add_keyframe!(sw, f, x0, nothing)
        est.pim = PreintegratedIMU(sw.kfs[end].state)
        est.last_kf_obs = _kf_obs(f)
        est.initialized = true
        return _publish!(est, f.t, sw.kfs[end].state)
    end
    f.t <= sw.kfs[end].t && return est.latest      # stale or duplicate frame
    integrate_until!(est, f.t)
    guess = predict(sw.kfs[end].state, est.pim)
    if !_is_keyframe(est, f)
        return _publish!(est, f.t, guess)
    end
    add_keyframe!(sw, f, guess, est.pim)
    est.pim = PreintegratedIMU(sw.kfs[end].state)
    est.last_kf_obs = _kf_obs(f)
    return _publish!(est, f.t, sw.kfs[end].state)
end

function _publish!(est::VIOEstimator, t, x)
    est.latest = x
    est.latest_t = t
    push!(est.trajectory, (t, x))
    length(est.trajectory) > est.trajectory_capacity && popfirst!(est.trajectory)
    est.health = check_invariants(x; limits=est.limits)
    return x
end

"""
    propagate(est, t) -> NavState

High-rate pose at time `t ≥` the last frame, from the newest keyframe and the
IMU samples queued so far (does not modify the estimator).
"""
function propagate(est::VIOEstimator, t::Real)
    est.initialized || return est.latest
    pim = est.pim
    tc = est.t_cursor
    last = est.last_imu
    noise = est.backend.noise
    for s in est.queue
        s.t > t && break
        if last !== nothing && s.t > tc
            pim = integrate(pim, (last.gyro + s.gyro) / 2, (last.accel + s.accel) / 2, s.t - tc, noise)
        end
        tc = max(tc, s.t)
        last = s
    end
    last !== nothing && t > tc && (pim = integrate(pim, last.gyro, last.accel, t - tc, noise))
    return predict(est.backend.kfs[end].state, pim)
end

"Estimated `(t, NavState)` at every processed frame."
trajectory(est::VIOEstimator) = est.trajectory
"Current keyframe states in the window."
keyframe_states(est::VIOEstimator) = keyframe_states(est.backend)
"Triangulated landmarks in the window."
landmark_positions(est::VIOEstimator) = landmark_positions(est.backend)
"Marginal covariance of the newest keyframe."
state_covariance(est::VIOEstimator) = state_covariance(est.backend)
"Latest state estimate."
current_state(est::VIOEstimator) = est.latest

# ---------------------------------------------------------------------------
# Threaded pipeline

"""
    GyroHistory(capacity)

Thread-safe record of the gyro-integrated body orientation over time, fed by
the IMU producer and queried by the front-end for rotation hints.
"""
mutable struct GyroHistory
    lock::ReentrantLock
    t::Vector{Float64}
    R::Vector{SMatrix{3,3,Float64,9}}
    last::Union{Nothing,ImuSample{Float64}}
    capacity::Int
end
GyroHistory(capacity::Integer=4000) =
    GyroHistory(ReentrantLock(), Float64[], SMatrix{3,3,Float64,9}[], nothing, Int(capacity))

function record!(h::GyroHistory, s::ImuSample, bg::SVector{3,Float64})
    lock(h.lock) do
        if h.last === nothing || isempty(h.R)
            push!(h.t, s.t)
            push!(h.R, SMatrix{3,3,Float64,9}(I))
        elseif s.t > h.last.t
            push!(h.t, s.t)
            push!(h.R, h.R[end] * so3_exp(((h.last.gyro + s.gyro) / 2 - bg) * (s.t - h.last.t)))
        end
        h.last = s
        if length(h.t) > h.capacity   # drop the older half in one go
            k = length(h.t) ÷ 2
            deleteat!(h.t, 1:k)
            deleteat!(h.R, 1:k)
        end
    end
    return h
end

function _orientation_at(h::GyroHistory, t::Float64)
    j = searchsortedfirst(h.t, t)
    (j > length(h.t) || (j == 1 && h.t[1] > t)) && return nothing
    h.t[j] == t && return h.R[j]
    s = (t - h.t[j-1]) / (h.t[j] - h.t[j-1])
    Ra = h.R[j-1]
    return Ra * so3_exp(s * so3_log(Ra' * h.R[j]))
end

"Body rotation from `t0` to `t1`, or `nothing` when the history does not cover both."
function rotation_between(h::GyroHistory, t0::Float64, t1::Float64)
    lock(h.lock) do
        R0 = _orientation_at(h, t0)
        R1 = _orientation_at(h, t1)
        (R0 === nothing || R1 === nothing) ? nothing : R0' * R1
    end
end

"""
    VIOPipeline(rig; frontend_params, estimator_kwargs..., imu_capacity=4096,
                frame_capacity=4, on_state=nothing)

Real-time pipeline: the visual front-end and the back-end run on separate
tasks (`Threads.@spawn`). IMU samples go through a lock-free SPSC ring
buffer ([`push_imu!`](@ref)); images through a bounded channel
([`push_frame!`](@ref)); feature frames from front-end to back-end through a
second bounded channel. `on_state(t, x, health)` is called by the back-end
task for every frame.

The IMU producer also integrates the gyro (with the back-end's latest bias)
into a short orientation history; the front-end uses it as a rotation hint
for KLT, so tracks survive fast rotations.
"""
mutable struct VIOPipeline{R<:AbstractCameraRig,E<:VIOEstimator}
    frontend::FrontEnd{R}
    estimator::E
    imu::SPSCRing{ImuSample{Float64}}
    gyro::GyroHistory
    gyro_bias::Threads.Atomic{Int}     # index into `bias_slots` (published by the back-end)
    bias_slots::Vector{SVector{3,Float64}}
    frames::Channel{Any}
    features::Channel{FeatureFrame}
    on_state::Any
    tasks::Vector{Task}
    lock::ReentrantLock
    imu_closed::Threads.Atomic{Bool}
end

function VIOPipeline(rig::AbstractCameraRig; frontend_params::FrontEndParams=FrontEndParams(),
                     imu_capacity::Integer=4096, frame_capacity::Integer=4, on_state=nothing,
                     kwargs...)
    return VIOPipeline(FrontEnd(rig; params=frontend_params), VIOEstimator(rig; kwargs...),
                       SPSCRing{ImuSample{Float64}}(imu_capacity), GyroHistory(),
                       Threads.Atomic{Int}(1), [zero(SVector{3,Float64}), zero(SVector{3,Float64})],
                       Channel{Any}(frame_capacity),
                       Channel{FeatureFrame}(frame_capacity), on_state, Task[], ReentrantLock(),
                       Threads.Atomic{Bool}(false))
end

"Push one IMU sample (non-blocking; returns `false` if the ring is full)."
function push_imu!(p::VIOPipeline, s::ImuSample)
    record!(p.gyro, s, p.bias_slots[p.gyro_bias[]])
    return trypush!(p.imu, s)
end

# The back-end publishes the gyro bias by writing the inactive slot, then
# flipping the index, so the producer never reads a half-written vector.
function _publish_bias!(p::VIOPipeline, bg::SVector{3,Float64})
    slot = 3 - p.gyro_bias[]
    p.bias_slots[slot] = bg
    p.gyro_bias[] = slot
end

"Push one synchronised exposure (blocks while the frame queue is full)."
push_frame!(p::VIOPipeline, t::Real, imgs::AbstractMatrix...) = put!(p.frames, (Float64(t), imgs))

"Push a precomputed feature frame straight to the back-end (bypasses the front-end)."
push_features!(p::VIOPipeline, f::FeatureFrame) = put!(p.features, f)

function _drain_imu!(p::VIOPipeline)
    while (s = trypop!(p.imu)) !== nothing
        add_imu!(p.estimator, s)
    end
end

"""
    start!(p::VIOPipeline) -> p

Spawn the front-end and back-end tasks.
"""
function start!(p::VIOPipeline)
    isempty(p.tasks) || error("pipeline already started")
    fe = Threads.@spawn begin
        try
            t_prev = NaN
            for (t, imgs) in p.frames
                hint = isnan(t_prev) ? nothing : rotation_between(p.gyro, t_prev, t)
                put!(p.features, process_frame!(p.frontend, t, imgs...; rotation_hint=hint))
                t_prev = t
            end
        finally
            close(p.features)
        end
    end
    be = Threads.@spawn begin
        for f in p.features
            # Wait until the IMU stream has caught up with the frame.
            while true
                _drain_imu!(p)
                latest_imu_time(p.estimator) >= f.t && break
                p.imu_closed[] && isempty(p.imu) && break
                sleep(0.0005)
            end
            x = lock(p.lock) do
                add_frame!(p.estimator, f)
            end
            _publish_bias!(p, x.bg)
            p.on_state === nothing || p.on_state(f.t, x, p.estimator.health)
        end
    end
    errormonitor(fe)
    errormonitor(be)
    push!(p.tasks, fe, be)
    return p
end

"""
    stop!(p::VIOPipeline) -> p

Signal end of input, let both tasks finish the queued work and wait for them.
"""
function stop!(p::VIOPipeline)
    p.imu_closed[] = true
    close(p.frames)
    foreach(wait, p.tasks)
    return p
end

"Thread-safe snapshot of the latest estimate."
current_state(p::VIOPipeline) = lock(() -> p.estimator.latest, p.lock)
trajectory(p::VIOPipeline) = lock(() -> copy(p.estimator.trajectory), p.lock)
