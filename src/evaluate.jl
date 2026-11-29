# Trajectory evaluation: alignment, absolute and relative trajectory error.

"""
    TrajectoryErrors

Summary statistics of a set of errors: `rmse`, `mean`, `median`, `max` and
the individual `errors`.
"""
struct TrajectoryErrors
    rmse::Float64
    mean::Float64
    median::Float64
    max::Float64
    errors::Vector{Float64}
end

function TrajectoryErrors(e::Vector{Float64})
    isempty(e) && return TrajectoryErrors(NaN, NaN, NaN, NaN, e)
    s = sort(e)
    n = length(s)
    med = isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2
    return TrajectoryErrors(sqrt(sum(abs2, e) / n), sum(e) / n, med, s[end], e)
end

Base.show(io::IO, e::TrajectoryErrors) =
    print(io, "TrajectoryErrors(rmse=", round(e.rmse; sigdigits=4), ", mean=", round(e.mean; sigdigits=4),
          ", median=", round(e.median; sigdigits=4), ", max=", round(e.max; sigdigits=4), ", n=", length(e.errors), ")")

"""
    align_trajectory(est, gt; mode=:posyaw) -> (R, t)

Rigid transform `x ↦ R x + t` that best maps the estimated positions `est`
onto the ground-truth positions `gt` (least squares, Umeyama without scale).
`mode` is `:posyaw` (yaw + translation, the 4 DoF unobservable in VIO),
`:se3` (full rotation + translation) or `:none`.
"""
function align_trajectory(est::AbstractVector, gt::AbstractVector; mode::Symbol=:posyaw)
    length(est) == length(gt) || throw(DimensionMismatch("est and gt must have the same length"))
    I3 = SMatrix{3,3,Float64,9}(I)
    (mode === :none || isempty(est)) && return I3, zero(SVector{3,Float64})
    μe = sum(SVector{3,Float64}, est) / length(est)
    μg = sum(SVector{3,Float64}, gt) / length(gt)
    C = zero(SMatrix{3,3,Float64,9})
    for (e, g) in zip(est, gt)
        C += (g - μg) * (e - μe)'
    end
    R = if mode === :se3
        F = svd(C)
        S = SMatrix{3,3,Float64,9}(1, 0, 0, 0, 1, 0, 0, 0, sign(det(F.U * F.Vt)))
        F.U * S * F.Vt
    elseif mode === :posyaw
        rotz(atan(C[2, 1] - C[1, 2], C[1, 1] + C[2, 2]))
    else
        throw(ArgumentError("mode must be :posyaw, :se3 or :none"))
    end
    return R, μg - R * μe
end

_position(x::NavState) = x.p
_position(x::StaticVector{3}) = SVector{3,Float64}(x)
_position(x::AbstractVector) = SVector{3,Float64}(x)

"""
    absolute_trajectory_error(est, gt; align=:posyaw) -> TrajectoryErrors

Absolute trajectory error (ATE): position error of every estimate after
aligning the whole trajectory to ground truth with [`align_trajectory`](@ref).

`est` is a vector of `(t, state)` pairs (as from [`trajectory`](@ref)); `gt`
is a callable `t -> NavState` or a time-sorted vector of `(t, state)` pairs
(linearly interpolated). States may be `NavState`s or positions.
"""
function absolute_trajectory_error(est::AbstractVector{<:Tuple}, gt; align::Symbol=:posyaw)
    pe = [_position(x) for (_, x) in est]
    pg = [_position(ground_truth_at(gt, t)) for (t, _) in est]
    R, t = align_trajectory(pe, pg; mode=align)
    return TrajectoryErrors([norm(R * e + t - g) for (e, g) in zip(pe, pg)])
end

"""
    relative_pose_error(est, gt; delta=1.0) -> (translation::TrajectoryErrors, rotation_deg::TrajectoryErrors)

Relative pose error (RPE) over windows of `delta` seconds: for each pair of
estimates `delta` apart, the error of the estimated relative motion against
the true one. Needs `NavState`s (for orientation). Independent of global
alignment, so it measures local drift.
"""
function relative_pose_error(est::AbstractVector{<:Tuple}, gt; delta::Real=1.0)
    et = Float64[]
    er = Float64[]
    ts = [t for (t, _) in est]
    for (i, (t0, x0)) in enumerate(est)
        j = searchsortedfirst(ts, t0 + delta)
        j > length(est) && break
        t1, x1 = est[j]
        g0, g1 = ground_truth_at(gt, t0), ground_truth_at(gt, t1)
        dRe = x0.R' * x1.R
        dRg = g0.R' * g1.R
        dpe = x0.R' * (x1.p - x0.p)
        dpg = g0.R' * (g1.p - g0.p)
        push!(et, norm(dpe - dpg))
        push!(er, rad2deg(norm(so3_log(dRg' * dRe))))
    end
    return TrajectoryErrors(et), TrajectoryErrors(er)
end

"""
    ground_truth_at(gt, t) -> NavState

Ground truth at time `t`: `gt(t)` for a callable, or linear interpolation
(geodesic for rotation) in a time-sorted vector of `(t, NavState)` pairs.
"""
ground_truth_at(gt, t::Real) = gt(t)
function ground_truth_at(gt::AbstractVector{<:Tuple}, t::Real)
    j = searchsortedfirst(gt, (t,); by=first)
    j <= 1 && return gt[1][2]
    j > length(gt) && return gt[end][2]
    (ta, a), (tb, b) = gt[j-1], gt[j]
    a isa NavState || return a + (b - a) * ((t - ta) / (tb - ta))
    s = (t - ta) / (tb - ta)
    R = a.R * so3_exp(s * so3_log(a.R' * b.R))
    lerp(u, v) = u + s * (v - u)
    return NavState(R, lerp(a.p, b.p), lerp(a.v, b.v), lerp(a.bg, b.bg), lerp(a.ba, b.ba))
end
