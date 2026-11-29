# Sliding-window state: keyframes, landmarks and the marginalisation prior.

"""
    BackEndParams(; kwargs...)

Back-end settings.

- `window_size`: keyframes kept in the window (oldest is marginalised).
- `max_iters`: Levenberg-Marquardt iterations per keyframe.
- `σ_px`: pixel noise of feature observations; `huber_px`: Huber threshold (px).
- `min_parallax_deg`, `min_depth`, `max_depth`, `max_reproj_px`: landmark
  triangulation and outlier gates.
- `kf_parallax_px`, `kf_min_tracked`, `kf_max_dt`: keyframe selection.
- `prior_σ_rp`, `prior_σ_yaw`, `prior_σ_p`, `prior_σ_v`, `prior_σ_bg`,
  `prior_σ_ba`: initial prior on the first keyframe (roll/pitch, yaw,
  position, velocity, biases); the yaw and position priors fix the four
  unobservable directions of VIO.
"""
Base.@kwdef struct BackEndParams
    window_size::Int = 10
    max_iters::Int = 8
    σ_px::Float64 = 1.0
    huber_px::Float64 = 2.0
    min_parallax_deg::Float64 = 1.0
    min_depth::Float64 = 0.1
    max_depth::Float64 = 200.0
    max_reproj_px::Float64 = 6.0
    kf_parallax_px::Float64 = 10.0
    kf_min_tracked::Int = 40
    kf_max_dt::Float64 = 0.5
    prior_σ_rp::Float64 = 0.02
    prior_σ_yaw::Float64 = 1e-4
    prior_σ_p::Float64 = 1e-4
    prior_σ_v::Float64 = 0.1
    prior_σ_bg::Float64 = 0.01
    prior_σ_ba::Float64 = 0.1
end

"""
A keyframe; `pim` holds the IMU motion from the previous keyframe and `Ω` the
information matrix of that IMU factor (cached: it is constant).
"""
mutable struct Keyframe
    id::Int
    t::Float64
    state::NavState{Float64}
    pim::Union{Nothing,PreintegratedIMU{Float64}}
    Ω::SMatrix{15,15,Float64,225}
end

"An observation of a landmark in keyframe `kf` by camera `cam`."
struct LandmarkObs
    kf::Int
    cam::Int
    uv::SVector{2,Float64}
end

"A 3D point in the world frame and its observations inside the window."
mutable struct Landmark
    id::Int
    P::SVector{3,Float64}
    triangulated::Bool
    obs::Vector{LandmarkObs}
end

"""
Gaussian prior left by marginalisation: the quadratic
`½ δᵀ H δ + gᵀ δ` in `δ = x ⊟ x_lin` over the keyframes `ids`.
"""
mutable struct MargPrior
    ids::Vector{Int}
    H::Matrix{Float64}
    g::Vector{Float64}
    xlin::Vector{NavState{Float64}}
end

"""
Linearised landmark blocks, stored flat so they are reused between
iterations: landmark `i` owns observation blocks `first[i]:first[i+1]-1`.
"""
struct LandmarkBlocks
    Hll::Vector{SMatrix{3,3,Float64,9}}
    gl::Vector{SVector{3,Float64}}
    inv::Vector{SMatrix{3,3,Float64,9}}
    first::Vector{Int}
    kf::Vector{Int}                          # window index of each observation
    W::Vector{SMatrix{6,3,Float64,18}}       # H_pose,landmark of each observation
end
LandmarkBlocks() = LandmarkBlocks(SMatrix{3,3,Float64,9}[], SVector{3,Float64}[], SMatrix{3,3,Float64,9}[],
                                  Int[], Int[], SMatrix{6,3,Float64,18}[])

function Base.empty!(b::LandmarkBlocks)
    foreach(empty!, (b.Hll, b.gl, b.inv, b.first, b.kf, b.W))
    push!(b.first, 1)
    return b
end

"Reusable buffers of the smoother (sized on demand)."
mutable struct SmootherWorkspace
    H::Matrix{Float64}
    g::Vector{Float64}
    Hr::Matrix{Float64}
    gr::Vector{Float64}
    δx::Vector{Float64}
    δp::Vector{Float64}
    Hδ::Vector{Float64}
    blocks::LandmarkBlocks
end
SmootherWorkspace() = SmootherWorkspace(zeros(0, 0), Float64[], zeros(0, 0), Float64[], Float64[],
                                        Float64[], Float64[], LandmarkBlocks())

function _ensure_size!(ws::SmootherWorkspace, D::Int)
    if size(ws.H, 1) != D
        ws.H = zeros(D, D)
        ws.Hr = zeros(D, D)
        resize!(ws.g, D); resize!(ws.gr, D); resize!(ws.δx, D)
    end
    return ws
end

"""
    SlidingWindowSmoother(rig, noise; params=BackEndParams())

Fixed-lag smoother over the last `params.window_size` keyframes, minimising
marginalisation prior + preintegrated IMU factors + robust reprojection
factors. Landmarks are eliminated with the Schur complement at every
Gauss-Newton step, so the linear system scales with the number of keyframes.
"""
mutable struct SlidingWindowSmoother{R<:AbstractCameraRig,C}
    rig::R
    cams::C
    noise::ImuNoise
    params::BackEndParams
    kfs::Vector{Keyframe}
    landmarks::Dict{Int,Landmark}
    prior::Union{Nothing,MargPrior}
    ws::SmootherWorkspace
    last_cost::Float64
    next_kf_id::Int
end

function SlidingWindowSmoother(rig::AbstractCameraRig, noise::ImuNoise=ImuNoise();
                               params::BackEndParams=BackEndParams())
    cams = cameras(rig)
    return SlidingWindowSmoother(rig, cams, noise, params, Keyframe[], Dict{Int,Landmark}(),
                                 nothing, SmootherWorkspace(), NaN, 1)
end

"Number of keyframes currently in the window."
window_length(sw::SlidingWindowSmoother) = length(sw.kfs)

"Window position of keyframe `id` (ids are consecutive, so this is O(1))."
@inline function kf_index(sw::SlidingWindowSmoother, id::Int)
    a = id - sw.kfs[1].id + 1
    1 <= a <= length(sw.kfs) || throw(ArgumentError("keyframe $id is not in the window"))
    return a
end

"Initial prior on the first keyframe from `params.prior_σ_*`."
function initial_prior(x::NavState{Float64}, P::BackEndParams)
    Ωw = Diagonal(SVector(1 / P.prior_σ_rp^2, 1 / P.prior_σ_rp^2, 1 / P.prior_σ_yaw^2))
    Ωφ = x.R' * Ωw * x.R            # world-frame rotation prior in body tangent space
    H = zeros(STATE_DIM, STATE_DIM)
    H[1:3, 1:3] .= Ωφ
    for k in 4:6
        H[k, k] = 1 / P.prior_σ_p^2
        H[k+3, k+3] = 1 / P.prior_σ_v^2
        H[k+6, k+6] = 1 / P.prior_σ_bg^2
        H[k+9, k+9] = 1 / P.prior_σ_ba^2
    end
    return H
end

"""
    add_keyframe!(sw, frame, guess, pim) -> Keyframe

Insert a keyframe at `frame.t` with initial state `guess` (normally the IMU
prediction) and the preintegrated motion `pim` from the previous keyframe
(`nothing` for the first). Then triangulate new landmarks, optimise the
window and, when it is over-full, marginalise the oldest keyframe.
"""
function add_keyframe!(sw::SlidingWindowSmoother, frame::FeatureFrame, guess::NavState{Float64},
                       pim::Union{Nothing,PreintegratedIMU{Float64}})
    first = isempty(sw.kfs)
    Ω = first ? zero(SMatrix{15,15,Float64,225}) : imu_information(pim, sw.noise)
    kf = Keyframe(sw.next_kf_id, frame.t, guess, first ? nothing : pim, Ω)
    sw.next_kf_id += 1
    if first
        sw.prior = MargPrior([kf.id], initial_prior(guess, sw.params), zeros(STATE_DIM), [guess])
    end
    push!(sw.kfs, kf)
    for o in frame.obs
        lm = get!(() -> Landmark(o.id, zero(SVector{3,Float64}), false, LandmarkObs[]), sw.landmarks, o.id)
        push!(lm.obs, LandmarkObs(kf.id, o.cam, o.uv))
    end
    triangulate_landmarks!(sw)
    optimize!(sw)
    remove_outliers!(sw)
    length(sw.kfs) > sw.params.window_size && marginalize_oldest!(sw)
    return sw.kfs[end]
end

"Camera pose and normalised ray of an observation."
function _view(sw::SlidingWindowSmoother, o::LandmarkObs)
    kf = sw.kfs[kf_index(sw, o.kf)]
    cam = sw.cams[o.cam]
    R_wc, c_w = camera_pose(cam, kf.state)
    return (R_wc, c_w, unproject(cam, o.uv))
end

"Reprojection error (px) of a landmark in one observation, `Inf` behind the camera."
function reproj_error(sw::SlidingWindowSmoother, P::SVector{3}, o::LandmarkObs)
    kf = sw.kfs[kf_index(sw, o.kf)]
    cam = sw.cams[o.cam]
    Pc = world_to_camera(cam, kf.state.R, kf.state.p, P)
    Pc[3] <= sw.params.min_depth && return Inf
    return norm(project(cam, Pc) - o.uv)
end

"""
    triangulate_landmarks!(sw)

Triangulate every landmark seen from at least two views whose rays subtend at
least `min_parallax_deg`, with positive depth and small reprojection error.
"""
function triangulate_landmarks!(sw::SlidingWindowSmoother)
    P = sw.params
    minpar = deg2rad(P.min_parallax_deg)
    for lm in values(sw.landmarks)
        lm.triangulated && continue
        length(lm.obs) >= 2 || continue
        views = [_view(sw, o) for o in lm.obs]
        X, ok = triangulate(views)
        ok || continue
        par = 0.0
        for a in 1:length(views), b in a+1:length(views)
            par = max(par, parallax_angle(X, views[a][2], views[b][2]))
        end
        par >= minpar || continue
        good = all(lm.obs) do o
            d = norm(X - _view(sw, o)[2])
            P.min_depth <= d <= P.max_depth && reproj_error(sw, X, o) < P.max_reproj_px
        end
        if good
            lm.P = X
            lm.triangulated = true
        end
    end
    return sw
end

"Landmarks that take part in the optimisation."
active_landmarks(sw::SlidingWindowSmoother) =
    [lm for lm in values(sw.landmarks) if lm.triangulated && length(lm.obs) >= 2]

"""
    remove_outliers!(sw)

Drop observations whose reprojection error exceeds `max_reproj_px`; a
landmark left with fewer than two observations is re-triangulated later.
"""
function remove_outliers!(sw::SlidingWindowSmoother)
    thr = sw.params.max_reproj_px
    for lm in values(sw.landmarks)
        lm.triangulated || continue
        filter!(o -> reproj_error(sw, lm.P, o) < thr, lm.obs)
        length(lm.obs) < 2 && (lm.triangulated = false)
    end
    return sw
end

"The keyframe states in window order."
keyframe_states(sw::SlidingWindowSmoother) = [k.state for k in sw.kfs]

"Triangulated landmark positions (world frame)."
landmark_positions(sw::SlidingWindowSmoother) = [lm.P for lm in values(sw.landmarks) if lm.triangulated]

"""
    state_covariance(sw) -> Matrix (15×15)

Marginal covariance of the newest keyframe state: the information matrix of
the window at the current estimate, landmarks eliminated, inverted. Computed
on demand (one extra linearisation), so it costs nothing when unused.
"""
function state_covariance(sw::SlidingWindowSmoother)
    isempty(sw.kfs) && return fill(NaN, STATE_DIM, STATE_DIM)
    lms = active_landmarks(sw)
    H, g, B = build_system!(sw, [k.state for k in sw.kfs], lms, [lm.P for lm in lms])
    schur_landmarks!(H, g, B, 0.0)
    n = size(H, 1)
    Σ = psd_pinv(Symmetric(H))
    r = n-STATE_DIM+1:n
    S = Σ[r, r]
    return (S + S') / 2
end
