# On-manifold IMU preintegration (Forster et al., IEEE T-RO 2017).

"""
    PreintegratedIMU{T}

All IMU measurements between two keyframes `i` and `j`, compressed into the
relative motion `(ΔR, Δv, Δp)` on `SO(3) × ℝ⁶`, its tangent-space covariance
`Σ` (ordered `[δφ, δv, δp]`), and the Jacobians with respect to the biases
used during integration (`bg_lin`, `ba_lin`) for first-order bias correction.

Immutable: [`integrate`](@ref) returns a new value, without heap allocation.
"""
struct PreintegratedIMU{T}
    ΔR::SMatrix{3,3,T,9}
    Δv::SVector{3,T}
    Δp::SVector{3,T}
    Σ::SMatrix{9,9,T,81}         # Propagated tangent-space covariance
    dt_total::T
    dR_dbg::SMatrix{3,3,T,9}
    dv_dbg::SMatrix{3,3,T,9}
    dv_dba::SMatrix{3,3,T,9}
    dp_dbg::SMatrix{3,3,T,9}
    dp_dba::SMatrix{3,3,T,9}
    bg_lin::SVector{3,T}
    ba_lin::SVector{3,T}
end

"""
    PreintegratedIMU(bg, ba)

Empty preintegration with bias linearisation point `(bg, ba)`.
"""
function PreintegratedIMU(bg::SVector{3,T}, ba::SVector{3,T}) where {T}
    I3 = SMatrix{3,3,T,9}(I)
    Z3 = zero(SMatrix{3,3,T,9})
    return PreintegratedIMU{T}(I3, zero(SVector{3,T}), zero(SVector{3,T}), zero(SMatrix{9,9,T,81}),
                               zero(T), Z3, Z3, Z3, Z3, Z3, bg, ba)
end
PreintegratedIMU(x::NavState) = PreintegratedIMU(x.bg, x.ba)

@inline function _blocks9(A11, A21, A31, A12, A22, A32, A13, A23, A33)
    return vcat(hcat(A11, A12, A13), hcat(A21, A22, A23), hcat(A31, A32, A33))
end

"""
    integrate(pim, ω, a, dt, noise::ImuNoise) -> PreintegratedIMU

Add one IMU interval of length `dt` with (raw, bias-uncorrected) angular rate
`ω` and specific force `a`, assumed constant over the interval.
"""
function integrate(pim::PreintegratedIMU{T}, ω::SVector{3,T}, a::SVector{3,T}, dt::T,
                   noise::ImuNoise) where {T}
    dt <= 0 && return pim
    ω̂ = ω - pim.bg_lin
    â = a - pim.ba_lin
    ΔR = pim.ΔR
    dR = so3_exp(ω̂ * dt)
    Jr = right_jacobian(ω̂ * dt)
    Ax = skew(â)
    I3 = SMatrix{3,3,T,9}(I)
    Z3 = zero(SMatrix{3,3,T,9})
    dt² = dt * dt

    # Position, then velocity, then rotation (each uses the previous values).
    Δp = pim.Δp + pim.Δv * dt + (ΔR * â) * (dt² / 2)
    Δv = pim.Δv + (ΔR * â) * dt
    ΔRn = ΔR * dR

    # Bias Jacobians (Forster et al., Appendix B).
    dp_dba = pim.dp_dba + pim.dv_dba * dt - ΔR * (dt² / 2)
    dp_dbg = pim.dp_dbg + pim.dv_dbg * dt - ΔR * Ax * pim.dR_dbg * (dt² / 2)
    dv_dba = pim.dv_dba - ΔR * dt
    dv_dbg = pim.dv_dbg - ΔR * Ax * pim.dR_dbg * dt
    dR_dbg = dR' * pim.dR_dbg - Jr * dt

    # Covariance propagation in [δφ, δv, δp].
    A = _blocks9(dR', -ΔR * Ax * dt, -ΔR * Ax * (dt² / 2),
                 Z3, I3, I3 * dt,
                 Z3, Z3, I3)
    Bg = vcat(Jr * dt, Z3, Z3)
    Ba = vcat(Z3, ΔR * dt, ΔR * (dt² / 2))
    qg = noise.σ_g^2 / dt       # continuous density → discrete variance
    qa = noise.σ_a^2 / dt
    Σ = A * pim.Σ * A' + qg * (Bg * Bg') + qa * (Ba * Ba')

    return PreintegratedIMU{T}(ΔRn, Δv, Δp, Σ, pim.dt_total + dt, dR_dbg, dv_dbg, dv_dba,
                               dp_dbg, dp_dba, pim.bg_lin, pim.ba_lin)
end

"""
    bias_corrected(pim, bg, ba) -> (ΔR, Δv, Δp)

Preintegrated deltas re-expressed at new biases using the stored first-order
Jacobians instead of re-integrating the raw measurements.
"""
@inline function bias_corrected(pim::PreintegratedIMU, bg::StaticVector{3}, ba::StaticVector{3})
    δbg = bg - pim.bg_lin
    δba = ba - pim.ba_lin
    ΔR = pim.ΔR * so3_exp(pim.dR_dbg * δbg)
    Δv = pim.Δv + pim.dv_dbg * δbg + pim.dv_dba * δba
    Δp = pim.Δp + pim.dp_dbg * δbg + pim.dp_dba * δba
    return ΔR, Δv, Δp
end

"""
    predict(xi, pim; g=GRAVITY) -> NavState

Propagate state `xi` through the preintegrated motion (biases unchanged).
"""
function predict(xi::NavState, pim::PreintegratedIMU; g=GRAVITY)
    ΔR, Δv, Δp = bias_corrected(pim, xi.bg, xi.ba)
    Δt = pim.dt_total
    R = xi.R * ΔR
    v = xi.v + g * Δt + xi.R * Δv
    p = xi.p + xi.v * Δt + g * (Δt^2 / 2) + xi.R * Δp
    return NavState(R, p, v, xi.bg, xi.ba)
end

"""
    imu_residual(xi, xj, pim; g=GRAVITY) -> SVector{15}

Residual of the preintegrated IMU factor: `[r_ΔR, r_Δv, r_Δp, r_bg, r_ba]`.
The first nine entries match the ordering of `pim.Σ`; the last six are the
bias random walk between `i` and `j`.
"""
@inline function imu_residual(xi::NavState, xj::NavState, pim::PreintegratedIMU; g=GRAVITY)
    ΔR, Δv, Δp = bias_corrected(pim, xi.bg, xi.ba)
    Δt = pim.dt_total
    RiT = xi.R'
    rR = so3_log(ΔR' * (RiT * xj.R))
    rv = RiT * (xj.v - xi.v - g * Δt) - Δv
    rp = RiT * (xj.p - xi.p - xi.v * Δt - g * (Δt^2 / 2)) - Δp
    return vcat(rR, rv, rp, xj.bg - xi.bg, xj.ba - xi.ba)
end

"""
    imu_information(pim, noise) -> SMatrix{15,15}

Information matrix (inverse covariance) of [`imu_residual`](@ref).
"""
function imu_information(pim::PreintegratedIMU{T}, noise::ImuNoise) where {T}
    Δt = max(pim.dt_total, T(1e-6))
    Σ9 = pim.Σ + T(1e-12) * SMatrix{9,9,T,81}(I)
    Ω9 = inv(Σ9)
    Ω9 = (Ω9 + Ω9') / 2
    wg = 1 / (noise.σ_bg^2 * Δt)
    wa = 1 / (noise.σ_ba^2 * Δt)
    Ω = zero(MMatrix{15,15,T,225})
    Ω[1:9, 1:9] .= Ω9
    for k in 10:12
        Ω[k, k] = wg
        Ω[k+3, k+3] = wa
    end
    return SMatrix(Ω)
end
