# Multiple-dispatch visual front-end: one `process_frame!` method per rig.

"""
    FeatureObs(id, cam, uv)

A feature track `id` observed by camera `cam` (index into [`cameras`](@ref))
at pixel `uv`.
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
stereo epipolar threshold `epipolar_px`, image `border` (px) and the
contrast below which an RGB image counts as too dark (`min_contrast`,
standard deviation of intensities).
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
end

"Temporal track state of one image stream."
mutable struct TrackStream
    cam::Int
    prev::Union{Nothing,ImagePyramid}
    pts::Vector{SVector{2,Float64}}
    ids::Vector{Int}
end
TrackStream(cam::Int) = TrackStream(cam, nothing, SVector{2,Float64}[], Int[])

"""
    FrontEnd(rig; params=FrontEndParams())

Visual front-end for `rig`. Feed images with [`process_frame!`](@ref), whose
signature depends on the rig type.
"""
mutable struct FrontEnd{R<:AbstractCameraRig}
    rig::R
    params::FrontEndParams
    streams::Vector{TrackStream}
    next_id::Int
    rng::Random.Xoshiro
end

nstreams(::MonoCam) = 1
nstreams(::StereoCam) = 1         # temporal tracking on the left image only
nstreams(::ThermalRGBCam) = 2     # independent RGB and thermal tracks

function FrontEnd(rig::AbstractCameraRig; params::FrontEndParams=FrontEndParams(), seed::Integer=1)
    return FrontEnd(rig, params, [TrackStream(i) for i in 1:nstreams(rig)], 1, Random.Xoshiro(seed))
end

"""
    track_stream!(fe, s, pyr) -> TrackStream

KLT-track the stream's features into `pyr`, reject outliers with a
forward-backward check and essential-matrix RANSAC, then top up with fresh
Shi-Tomasi corners.
"""
function track_stream!(fe::FrontEnd, s::TrackStream, pyr::ImagePyramid)
    P = fe.params
    cam = cameras(fe.rig)[s.cam]
    sz = size(pyr)
    if s.prev !== nothing && !isempty(s.pts)
        n = length(s.pts)
        newpts = similar(s.pts)
        keep = falses(n)
        Threads.@threads for k in 1:n
            q, ok = klt_track(s.prev, pyr, s.pts[k]; params=P.klt)
            if ok && in_image(sz, q, P.border)
                b, okb = klt_track(pyr, s.prev, q; params=P.klt)
                ok = okb && sum(abs2, b - s.pts[k]) < P.fb_thresh^2
            else
                ok = false
            end
            newpts[k] = q
            keep[k] = ok
        end
        if count(keep) >= 8
            sel = findall(keep)
            x1 = [unproject(cam, s.pts[k])[SOneTo(2)] for k in sel]
            x2 = [unproject(cam, newpts[k])[SOneTo(2)] for k in sel]
            inl = ransac_essential(x1, x2; thresh=P.ransac_px / focal(cam), rng=fe.rng)
            keep[sel[.!inl]] .= false
        end
        s.pts = newpts[keep]
        s.ids = s.ids[keep]
    else
        empty!(s.pts)
        empty!(s.ids)
    end
    need = P.max_features - length(s.pts)
    if need > 0
        fresh = shi_tomasi(pyr, need; min_dist=P.min_dist, quality=P.quality,
                           border=P.border, existing=s.pts)
        for p in fresh
            push!(s.pts, p)
            push!(s.ids, fe.next_id)
            fe.next_id += 1
        end
    end
    s.prev = pyr
    return s
end

_emit!(obs, s::TrackStream) =
    foreach(k -> push!(obs, FeatureObs(s.ids[k], s.cam, s.pts[k])), eachindex(s.pts))

"""
    process_frame!(fe::FrontEnd{<:MonoCam}, t, img) -> FeatureFrame

Monocular front-end: Shi-Tomasi corners tracked with pyramidal KLT, outliers
rejected by forward-backward consistency and essential-matrix RANSAC.
"""
function process_frame!(fe::FrontEnd{<:MonoCam}, t::Real, img::AbstractMatrix)
    s = track_stream!(fe, fe.streams[1], ImagePyramid(img, fe.params.levels))
    obs = FeatureObs[]
    _emit!(obs, s)
    return FeatureFrame(Float64(t), obs)
end

"Essential matrix mapping left-camera rays to the epipolar lines of the right camera."
function stereo_essential(rig::StereoCam)
    T_lr = inv_pose(rig.left.T_bc) * rig.right.T_bc   # right → left
    T_rl = inv_pose(T_lr)                             # left → right
    return skew(translation(T_rl)) * rotation(T_rl)
end

"""
    process_frame!(fe::FrontEnd{<:StereoCam}, t, img_l, img_r) -> FeatureFrame

Stereo front-end: temporal KLT on the left image; each left feature is
matched into the right image by KLT and kept only if it satisfies the
epipolar constraint, giving metric depth from the first frame.
"""
function process_frame!(fe::FrontEnd{<:StereoCam}, t::Real, img_l::AbstractMatrix,
                        img_r::AbstractMatrix)
    P = fe.params
    rig = fe.rig
    pl = ImagePyramid(img_l, P.levels)
    pr = ImagePyramid(img_r, P.levels)
    s = track_stream!(fe, fe.streams[1], pl)
    obs = FeatureObs[]
    _emit!(obs, s)
    E = stereo_essential(rig)
    n = length(s.pts)
    right = Vector{Tuple{Bool,SVector{2,Float64}}}(undef, n)
    Threads.@threads for k in 1:n
        pL = s.pts[k]
        q, ok = klt_track(pl, pr, pL; params=P.klt)
        if ok && in_image(size(pr), q, P.border)
            xl = unproject(rig.left, pL)
            xr = unproject(rig.right, q)
            l = E * xl                      # epipolar line in right normalised coords
            dist = abs(dot(xr, l)) / sqrt(l[1]^2 + l[2]^2) * focal(rig.right)
            ok = dist < P.epipolar_px
        else
            ok = false
        end
        right[k] = (ok, q)
    end
    for k in 1:n
        right[k][1] && push!(obs, FeatureObs(s.ids[k], 2, right[k][2]))
    end
    return FeatureFrame(Float64(t), obs)
end

"Contrast-normalised gradient magnitude: invariant to the thermal/visible intensity mapping."
function gradient_image(img::AbstractMatrix)
    g = to_gray(img)
    Ix, Iy = gradients(g)
    M = sqrt.(Ix .^ 2 .+ Iy .^ 2)
    m = maximum(M)
    return m > 0 ? M ./ m : M
end

_contrast(img::AbstractMatrix) = (g = to_gray(img); sqrt(sum(abs2, g .- sum(g) / length(g)) / length(g)))

"""
    process_frame!(fe::FrontEnd{<:ThermalRGBCam}, t, img_rgb, img_th) -> FeatureFrame

Cross-spectral front-end: the RGB stream is tracked on intensity, the thermal
stream on contrast-normalised gradient magnitude (robust to the non-linear
radiometry of thermal sensors). When the RGB image is too dark
(`params.min_contrast`) its tracks are dropped and odometry continues on the
thermal tracks alone; both streams feed the back-end as separate cameras.
"""
function process_frame!(fe::FrontEnd{<:ThermalRGBCam}, t::Real, img_rgb::AbstractMatrix,
                        img_th::AbstractMatrix)
    P = fe.params
    obs = FeatureObs[]
    srgb, sth = fe.streams[1], fe.streams[2]
    if _contrast(img_rgb) >= P.min_contrast
        _emit!(obs, track_stream!(fe, srgb, ImagePyramid(img_rgb, P.levels)))
    else
        srgb.prev = nothing   # lighting degraded: restart RGB tracks when it recovers
        empty!(srgb.pts)
        empty!(srgb.ids)
    end
    _emit!(obs, track_stream!(fe, sth, ImagePyramid(gradient_image(img_th), P.levels)))
    return FeatureFrame(Float64(t), obs)
end
