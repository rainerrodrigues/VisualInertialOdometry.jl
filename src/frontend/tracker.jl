# Multiple-dispatch visual front-end: one `process_frame!` method per rig.

"""
    FeatureObs(id, cam, uv)

A feature track `id` observed by camera `cam` (index into [`cameras`](@ref))
at pixel `uv` (undistorted, i.e. in the ideal pinhole image).
"""
struct FeatureObs
    id::Int
    cam::Int
    uv::SVector{2,Float64}
end

"""
    FeatureFrame(t, obs)

All feature observations of one synchronised camera exposure at time `t`.
This is the only thing the back-end consumes, so feature tracks from any
source (simulation, another detector) can be fed in directly.
"""
struct FeatureFrame
    t::Float64
    obs::Vector{FeatureObs}
end

"""
    FrontEndParams(; kwargs...)

Front-end settings: `max_features` per stream, corner spacing `min_dist`
(px), Shi-Tomasi `quality`, pyramid `levels`, KLT settings `klt`,
forward-backward check `fb_thresh` (px), RANSAC threshold `ransac_px`,
stereo epipolar threshold `epipolar_px`, image `border` (px), the contrast
below which an RGB image counts as too dark (`min_contrast`, standard
deviation of intensities) and the fraction of `max_features` that must be
missing before new corners are detected (`redetect_fraction`; detection is
the most expensive step, so it is skipped while tracks are plentiful).
"""
Base.@kwdef struct FrontEndParams
    max_features::Int = 150
    min_dist::Float64 = 20.0
    quality::Float64 = 0.01
    levels::Int = 3
    klt::KLTParams = KLTParams()
    fb_thresh::Float64 = 1.0
    ransac_px::Float64 = 1.0
    epipolar_px::Float64 = 2.0
    border::Int = 10
    min_contrast::Float64 = 0.02
    redetect_fraction::Float64 = 0.1
end

"Temporal track state of one image stream, with double-buffered pyramids."
mutable struct TrackStream
    cam::Int
    prev::ImagePyramid
    curr::ImagePyramid
    has_prev::Bool
    pts::Vector{SVector{2,Float64}}       # raw (distorted) pixel positions
    ids::Vector{Int}
    newpts::Vector{SVector{2,Float64}}
    keep::Vector{Bool}
    corners::CornerWorkspace
end
TrackStream(cam::Int) = TrackStream(cam, ImagePyramid(), ImagePyramid(), false, SVector{2,Float64}[], Int[],
                                    SVector{2,Float64}[], Bool[], CornerWorkspace())

function _reset!(s::TrackStream)
    s.has_prev = false
    empty!(s.pts)
    empty!(s.ids)
    return s
end

"""
    FrontEnd(rig; params=FrontEndParams(), seed=1)

Visual front-end for `rig`. Feed images with [`process_frame!`](@ref), whose
signature depends on the rig type. All per-frame buffers (pyramids, corner
maps, KLT patches) live here and are reused.
"""
mutable struct FrontEnd{R<:AbstractCameraRig}
    rig::R
    params::FrontEndParams
    streams::Vector{TrackStream}
    next_id::Int
    rng::Random.Xoshiro
    klt::Vector{KLTBuffer}            # one per worker chunk
    aux::ImagePyramid                 # right / gradient image
    gradbuf::Matrix{Float32}
end

nstreams(::MonoCam) = 1
nstreams(::StereoCam) = 1         # temporal tracking on the left image only
nstreams(::ThermalRGBCam) = 2     # independent RGB and thermal tracks

function FrontEnd(rig::AbstractCameraRig; params::FrontEndParams=FrontEndParams(), seed::Integer=1)
    return FrontEnd(rig, params, [TrackStream(i) for i in 1:nstreams(rig)], 1, Random.Xoshiro(seed),
                    [KLTBuffer(params.klt) for _ in 1:Threads.nthreads()], ImagePyramid(),
                    zeros(Float32, 0, 0))
end

"""
    foreach_chunk(f, fe, n)

Run `f(k, buf)` for `k in 1:n`, split into one chunk per thread; each chunk
owns a KLT buffer, so tracking allocates nothing.
"""
function foreach_chunk(f, fe::FrontEnd, n::Int)
    nc = min(length(fe.klt), max(1, cld(n, 16)))
    nc == 1 && return _run_chunk(f, fe.klt[1], 1, 1, n)
    @sync for c in 1:nc
        Threads.@spawn _run_chunk(f, fe.klt[c], c, nc, n)
    end
end

# A function barrier keeps each task's buffer local (a variable assigned
# both here and in the spawning function would be shared between tasks).
function _run_chunk(f, buf::KLTBuffer, c::Int, step::Int, n::Int)
    for k in c:step:n
        f(k, buf)
    end
end

"""
    rotation_prediction(cam, R_prev_curr) -> SMatrix{3,3}

Rotation that maps rays of `cam` at the previous frame into the current
frame, given the body rotation `R_prev_curr` between the two (e.g. integrated
gyro). Used to predict feature motion for KLT.
"""
rotation_prediction(cam::MonoCam, R_prev_curr::StaticMatrix{3,3}) =
    rotation(cam.T_bc)' * R_prev_curr' * rotation(cam.T_bc)

"Predicted raw pixel of a feature after a pure camera rotation `Rc`."
function predict_pixel(cam::MonoCam, uv::SVector{2,Float64}, Rc::StaticMatrix{3,3})
    ray = Rc * unproject(cam, undistort_point(cam, uv))
    ray[3] <= 1e-6 && return uv
    return distorted_pixel(cam, SVector(ray[1] / ray[3], ray[2] / ray[3]))
end

"Normalised (undistorted) image coordinates of a raw pixel."
@inline _normalized(cam::MonoCam, uv) = unproject(cam, undistort_point(cam, uv))[SOneTo(2)]

"""
    track_stream!(fe, s, img; rotation_hint=nothing) -> TrackStream

Build the image pyramid, KLT-track the stream's features into it (seeded by
the gyro `rotation_hint` when given), reject outliers with a forward-backward
check and essential-matrix RANSAC, then top up with Shi-Tomasi corners.
"""
function track_stream!(fe::FrontEnd, s::TrackStream, img::AbstractMatrix; rotation_hint=nothing)
    P = fe.params
    cam = cameras(fe.rig)[s.cam]
    pyr = build_pyramid!(s.curr, img, P.levels)
    sz = size(pyr)
    n = length(s.pts)
    if s.has_prev && n > 0
        resize!(s.newpts, n)
        resize!(s.keep, n)
        Rc = rotation_hint === nothing ? nothing : rotation_prediction(cam, rotation_hint)
        prevpyr, pts, newpts, keep = s.prev, s.pts, s.newpts, s.keep
        klt = P.klt
        fb² = P.fb_thresh^2
        border = P.border
        foreach_chunk(fe, n) do k, buf
            p = pts[k]
            guess = Rc === nothing ? p : predict_pixel(cam, p, Rc)
            q, ok = klt_track(prevpyr, pyr, p, guess; params=klt, buf)
            if ok && in_image(sz, q, border)
                b, okb = klt_track(pyr, prevpyr, q, p; params=klt, buf)   # back-track towards p
                ok = okb && sum(abs2, b - p) < fb²
            else
                ok = false
            end
            newpts[k] = q
            keep[k] = ok
        end
        nk = count(keep)
        if nk >= 8
            sel = findall(keep)
            x1 = [_normalized(cam, pts[k]) for k in sel]
            x2 = [_normalized(cam, newpts[k]) for k in sel]
            inl = ransac_essential(x1, x2; thresh=P.ransac_px / focal(cam), rng=fe.rng)
            for (j, k) in enumerate(sel)
                keep[k] &= inl[j]
            end
        end
        # Compact in place.
        m = 0
        @inbounds for k in 1:n
            if keep[k]
                m += 1
                pts[m] = newpts[k]
                s.ids[m] = s.ids[k]
            end
        end
        resize!(pts, m)
        resize!(s.ids, m)
    else
        empty!(s.pts)
        empty!(s.ids)
    end
    need = P.max_features - length(s.pts)
    if need > 0 && (need >= P.redetect_fraction * P.max_features || isempty(s.pts))
        fresh = shi_tomasi(pyr, need; min_dist=P.min_dist, quality=P.quality, border=P.border,
                           existing=s.pts, ws=s.corners)
        for p in fresh
            push!(s.pts, p)
            push!(s.ids, fe.next_id)
            fe.next_id += 1
        end
    end
    s.prev, s.curr = s.curr, s.prev    # current pyramid becomes the reference
    s.has_prev = true
    return s
end

function _emit!(obs, fe::FrontEnd, s::TrackStream)
    cam = cameras(fe.rig)[s.cam]
    sizehint!(obs, length(obs) + length(s.pts))
    for k in eachindex(s.pts)
        push!(obs, FeatureObs(s.ids[k], s.cam, undistort_point(cam, s.pts[k])))
    end
    return obs
end

"""
    process_frame!(fe::FrontEnd{<:MonoCam}, t, img; rotation_hint=nothing) -> FeatureFrame

Monocular front-end: Shi-Tomasi corners tracked with pyramidal KLT, outliers
rejected by forward-backward consistency and essential-matrix RANSAC.
`rotation_hint` is the body rotation from the previous frame to this one
(e.g. from [`gyro_rotation`](@ref)); it seeds KLT so fast rotations do not
break tracks.
"""
function process_frame!(fe::FrontEnd{<:MonoCam}, t::Real, img::AbstractMatrix; rotation_hint=nothing)
    s = track_stream!(fe, fe.streams[1], img; rotation_hint)
    return FeatureFrame(Float64(t), _emit!(FeatureObs[], fe, s))
end

"Essential matrix mapping left-camera rays to the epipolar lines of the right camera."
function stereo_essential(rig::StereoCam)
    T_lr = inv_pose(rig.left.T_bc) * rig.right.T_bc   # right → left
    T_rl = inv_pose(T_lr)                             # left → right
    return skew(translation(T_rl)) * rotation(T_rl)
end

"""
    process_frame!(fe::FrontEnd{<:StereoCam}, t, img_l, img_r; rotation_hint=nothing) -> FeatureFrame

Stereo front-end: temporal KLT on the left image; each left feature is
matched into the right image by KLT and kept only if it satisfies the
epipolar constraint, giving metric depth from the first frame.
"""
function process_frame!(fe::FrontEnd{<:StereoCam}, t::Real, img_l::AbstractMatrix,
                        img_r::AbstractMatrix; rotation_hint=nothing)
    P = fe.params
    rig = fe.rig
    s = track_stream!(fe, fe.streams[1], img_l; rotation_hint)
    pl = s.prev                                    # just-built left pyramid
    pr = build_pyramid!(fe.aux, img_r, P.levels)
    obs = _emit!(FeatureObs[], fe, s)
    E = stereo_essential(rig)
    n = length(s.pts)
    resize!(s.newpts, n)
    resize!(s.keep, n)
    pts, rpts, ok_r = s.pts, s.newpts, s.keep
    fr = focal(rig.right)
    foreach_chunk(fe, n) do k, buf
        q, ok = klt_track(pl, pr, pts[k]; params=P.klt, buf)
        if ok && in_image(size(pr), q, P.border)
            xl = unproject(rig.left, undistort_point(rig.left, pts[k]))
            xr = unproject(rig.right, undistort_point(rig.right, q))
            l = E * xl                      # epipolar line in right normalised coords
            ok = abs(dot(xr, l)) / sqrt(l[1]^2 + l[2]^2) * fr < P.epipolar_px
        else
            ok = false
        end
        rpts[k] = q
        ok_r[k] = ok
    end
    for k in 1:n
        ok_r[k] && push!(obs, FeatureObs(s.ids[k], 2, undistort_point(rig.right, rpts[k])))
    end
    return FeatureFrame(Float64(t), obs)
end

"""
    gradient_image!(out, img) -> out

Contrast-normalised gradient magnitude: invariant to the thermal/visible
intensity mapping.
"""
function gradient_image!(out::Matrix{Float32}, img::AbstractMatrix)
    g = to_gray(img)
    h, w = size(g)
    m = 0f0
    @inbounds for x in 1:w, y in 1:h
        gx = (g[y, min(x + 1, w)] - g[y, max(x - 1, 1)]) / 2
        gy = (g[min(y + 1, h), x] - g[max(y - 1, 1), x]) / 2
        out[y, x] = sqrt(gx^2 + gy^2)
        m = max(m, out[y, x])
    end
    m > 0 && (out ./= m)
    return out
end
gradient_image(img::AbstractMatrix) = gradient_image!(Matrix{Float32}(undef, size(img)), img)

function _contrast(img::AbstractMatrix)
    μ = sum(Float64, img) / length(img)
    return sqrt(sum(x -> (Float64(x) - μ)^2, img) / length(img))
end

"""
    process_frame!(fe::FrontEnd{<:ThermalRGBCam}, t, img_rgb, img_th; rotation_hint=nothing) -> FeatureFrame

Cross-spectral front-end: the RGB stream is tracked on intensity, the thermal
stream on contrast-normalised gradient magnitude (robust to the non-linear
radiometry of thermal sensors). When the RGB image is too dark
(`params.min_contrast`) its tracks are dropped and odometry continues on the
thermal tracks alone; both streams feed the back-end as separate cameras.
"""
function process_frame!(fe::FrontEnd{<:ThermalRGBCam}, t::Real, img_rgb::AbstractMatrix,
                        img_th::AbstractMatrix; rotation_hint=nothing)
    obs = FeatureObs[]
    srgb, sth = fe.streams[1], fe.streams[2]
    if _contrast(img_rgb) >= fe.params.min_contrast
        _emit!(obs, fe, track_stream!(fe, srgb, img_rgb; rotation_hint))
    else
        _reset!(srgb)   # lighting degraded: restart RGB tracks when it recovers
    end
    size(fe.gradbuf) == size(img_th) || (fe.gradbuf = Matrix{Float32}(undef, size(img_th)))
    _emit!(obs, fe, track_stream!(fe, sth, gradient_image!(fe.gradbuf, img_th); rotation_hint))
    return FeatureFrame(Float64(t), obs)
end

# ---------------------------------------------------------------------------
# Gyro integration for rotation hints

"""
    gyro_rotation(imu, t0, t1; bg=0) -> SMatrix{3,3}

Body rotation from `t0` to `t1` (`R_t0_t1`) integrated from the angular
rates of the time-sorted IMU samples `imu` (midpoint rule), with gyro bias
`bg` removed. Use as `rotation_hint` for [`process_frame!`](@ref).
"""
function gyro_rotation(imu::AbstractVector{<:ImuSample}, t0::Real, t1::Real; bg=zero(SVector{3,Float64}))
    R = SMatrix{3,3,Float64,9}(I)
    t1 <= t0 && return R
    for k in 1:length(imu)-1
        a, b = imu[k], imu[k+1]
        lo, hi = max(a.t, t0), min(b.t, t1)
        hi > lo || continue
        R = R * so3_exp(((a.gyro + b.gyro) / 2 - bg) * (hi - lo))
    end
    return R
end
