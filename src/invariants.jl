# Runtime numerical invariants checked before odometry leaves the estimator.

"""
    InvariantLimits(; orth_tol=1e-6, max_speed=50.0, max_gyro_bias=0.5, max_accel_bias=2.0)

Bounds used by [`check_invariants`](@ref): tolerance on `‖RᵀR - I‖`, maximum
speed (m/s) and maximum bias magnitudes (rad/s, m/s²).
"""
Base.@kwdef struct InvariantLimits
    orth_tol::Float64 = 1e-6
    max_speed::Float64 = 50.0
    max_gyro_bias::Float64 = 0.5
    max_accel_bias::Float64 = 2.0
end

"""
    InvariantReport

Result of [`check_invariants`](@ref): `ok` and a list of human-readable
`violations`.
"""
struct InvariantReport
    ok::Bool
    violations::Vector{String}
end

Base.show(io::IO, r::InvariantReport) =
    r.ok ? print(io, "InvariantReport(ok)") : print(io, "InvariantReport(", join(r.violations, "; "), ")")

"Thrown by [`assert_invariants`](@ref)."
struct InvariantViolation <: Exception
    report::InvariantReport
end
Base.showerror(io::IO, e::InvariantViolation) =
    print(io, "VIO invariant violated: ", join(e.report.violations, "; "))

_rotation_violations!(v, name, R, tol) = begin
    all(isfinite, R) || return push!(v, "$name is not finite")
    e = maximum(abs, R' * R - I)
    e > tol && push!(v, "$name is not orthogonal (‖RᵀR - I‖∞ = $(round(e; sigdigits=3)))")
    d = det(R)
    abs(d - 1) > sqrt(tol) && push!(v, "$name has det = $(round(d; sigdigits=6)) ≠ 1")
    v
end

function _pd_violations!(v, name, Σ)
    all(isfinite, Σ) || return push!(v, "$name is not finite")
    S = Matrix(Σ)
    maximum(abs, S - S'; init=0.0) > 1e-8 * max(1.0, maximum(abs, S; init=0.0)) &&
        push!(v, "$name is not symmetric")
    isposdef(Symmetric((S + S') / 2)) || push!(v, "$name is not positive definite")
    v
end

"""
    check_invariants(x::NavState; Σ=nothing, limits=InvariantLimits()) -> InvariantReport

Check `RᵀR = I` and `det R = 1`, finiteness, bounded speed and biases, and
(when given) that the covariance `Σ` is symmetric positive definite.
"""
function check_invariants(x::NavState; Σ=nothing, limits::InvariantLimits=InvariantLimits())
    v = String[]
    _rotation_violations!(v, "R", x.R, limits.orth_tol)
    for (name, vec) in (("p", x.p), ("v", x.v), ("bg", x.bg), ("ba", x.ba))
        all(isfinite, vec) || push!(v, "$name is not finite")
    end
    norm(x.v) > limits.max_speed && push!(v, "speed $(round(norm(x.v); digits=2)) m/s exceeds $(limits.max_speed)")
    norm(x.bg) > limits.max_gyro_bias && push!(v, "gyro bias $(round(norm(x.bg); sigdigits=3)) exceeds $(limits.max_gyro_bias)")
    norm(x.ba) > limits.max_accel_bias && push!(v, "accel bias $(round(norm(x.ba); sigdigits=3)) exceeds $(limits.max_accel_bias)")
    Σ === nothing || _pd_violations!(v, "Σ", Σ)
    return InvariantReport(isempty(v), v)
end

"""
    check_invariants(pim::PreintegratedIMU; limits=InvariantLimits()) -> InvariantReport

Check that `ΔR` is a rotation and the preintegration covariance is positive
definite (after at least one integration step).
"""
function check_invariants(pim::PreintegratedIMU; limits::InvariantLimits=InvariantLimits())
    v = String[]
    _rotation_violations!(v, "ΔR", pim.ΔR, limits.orth_tol)
    pim.dt_total > 0 && _pd_violations!(v, "Σ_preint", pim.Σ)
    return InvariantReport(isempty(v), v)
end

"""
    assert_invariants(args...; kwargs...)

[`check_invariants`](@ref), throwing [`InvariantViolation`](@ref) on failure.
"""
function assert_invariants(args...; kwargs...)
    r = check_invariants(args...; kwargs...)
    r.ok || throw(InvariantViolation(r))
    return r
end
