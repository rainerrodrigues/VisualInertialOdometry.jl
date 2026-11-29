# SO(3) Lie-group primitives on stack-allocated StaticArrays.
#
# Every function here is generic in the element type so ForwardDiff dual
# numbers flow through it; small-angle branches avoid `sqrt(0)` and `acos(1)`,
# whose derivatives are undefined, so Jacobians at the identity are exact.

"""
    skew(ω) -> SMatrix{3,3}

The skew-symmetric matrix `[ω]×` such that `skew(ω) * v == ω × v`.
"""
@inline skew(ω::StaticVector{3,T}) where {T} =
    SMatrix{3,3,T,9}(zero(T), ω[3], -ω[2], -ω[3], zero(T), ω[1], ω[2], -ω[1], zero(T))

"""
    vee(S) -> SVector{3}

Inverse of [`skew`](@ref) (uses the antisymmetric part of `S`).
"""
@inline vee(S::StaticMatrix{3,3}) =
    SVector((S[3, 2] - S[2, 3]) / 2, (S[1, 3] - S[3, 1]) / 2, (S[2, 1] - S[1, 2]) / 2)

const SMALL_ANGLE² = 1e-10

"""
    so3_exp(ω) -> SMatrix{3,3}

Exponential map `Exp: ℝ³ → SO(3)` (Rodrigues' formula).
"""
@inline function so3_exp(ω::StaticVector{3,T}) where {T}
    θ² = dot(ω, ω)
    W = skew(ω)
    I3 = SMatrix{3,3,T,9}(I)
    if θ² < SMALL_ANGLE²
        return I3 + W + W * W / 2
    end
    θ = sqrt(θ²)
    return I3 + (sin(θ) / θ) * W + ((1 - cos(θ)) / θ²) * (W * W)
end

"""
    so3_log(R) -> SVector{3}

Logarithm map `Log: SO(3) → ℝ³`, the inverse of [`so3_exp`](@ref) on rotations
with angle in `[0, π]`.
"""
@inline function so3_log(R::StaticMatrix{3,3,T}) where {T}
    c = clamp((tr(R) - 1) / 2, -one(T), one(T))
    v = vee(R)                      # = sin(θ) a
    s² = dot(v, v)
    if c > 0 && s² < SMALL_ANGLE²
        return v * (1 + s² / 6)     # θ/sin θ ≈ 1 + θ²/6
    end
    if c < -0.99                    # near π: recover the axis from R + I
        θ = acos(c)
        B = (R + R') / 2 + (-c) * SMatrix{3,3,T,9}(I)  # = (1 - cosθ) a aᵀ
        j = argmax(SVector(B[1, 1], B[2, 2], B[3, 3]))
        a = B[:, j] / sqrt(B[j, j])
        a = dot(a, v) < 0 ? -a : a
        return θ * a / norm(a)
    end
    θ = acos(c)
    return v * (θ / sin(θ))
end

"""
    right_jacobian(ω) -> SMatrix{3,3}

Right Jacobian of SO(3): `Exp(ω + δ) ≈ Exp(ω) Exp(Jr(ω) δ)`.
"""
@inline function right_jacobian(ω::StaticVector{3,T}) where {T}
    θ² = dot(ω, ω)
    W = skew(ω)
    I3 = SMatrix{3,3,T,9}(I)
    θ² < SMALL_ANGLE² && return I3 - W / 2 + W * W / 6
    θ = sqrt(θ²)
    return I3 - ((1 - cos(θ)) / θ²) * W + ((θ - sin(θ)) / (θ² * θ)) * (W * W)
end

"""
    right_jacobian_inv(ω) -> SMatrix{3,3}

Inverse of [`right_jacobian`](@ref): `Log(Exp(ω) Exp(δ)) ≈ ω + Jr⁻¹(ω) δ`.
"""
@inline function right_jacobian_inv(ω::StaticVector{3,T}) where {T}
    θ² = dot(ω, ω)
    W = skew(ω)
    I3 = SMatrix{3,3,T,9}(I)
    θ² < SMALL_ANGLE² && return I3 + W / 2 + W * W / 12
    θ = sqrt(θ²)
    return I3 + W / 2 + (1 / θ² - (1 + cos(θ)) / (2θ * sin(θ))) * (W * W)
end

"""
    orthonormalize(R) -> SMatrix{3,3}

Nearest rotation matrix to `R` (SVD projection), used to scrub accumulated
floating-point drift out of long integrations.
"""
function orthonormalize(R::StaticMatrix{3,3,T}) where {T}
    F = svd(R)
    U, V = F.U, F.V
    D = SMatrix{3,3,T,9}(1, 0, 0, 0, 1, 0, 0, 0, sign(det(U * V')))
    return SMatrix{3,3,T,9}(U * D * V')
end

"""
    rot_from_two_vectors(a, b) -> SMatrix{3,3}

Smallest rotation `R` with `R * normalize(a) == normalize(b)`.
"""
function rot_from_two_vectors(a::StaticVector{3,T}, b::StaticVector{3,T}) where {T}
    a, b = normalize(a), normalize(b)
    v = cross(a, b)
    c = dot(a, b)
    if c < -1 + 1e-9  # opposite vectors: rotate π about any perpendicular axis
        ax = abs(a[1]) < 0.9 ? SVector{3,T}(1, 0, 0) : SVector{3,T}(0, 1, 0)
        ax = normalize(cross(a, ax))
        return so3_exp(T(π) * ax)
    end
    W = skew(v)
    return SMatrix{3,3,T,9}(I) + W + W * W / (1 + c)
end

"Rotation about the world z axis (yaw)."
rotz(ψ::T) where {T<:Real} = SMatrix{3,3,T,9}(cos(ψ), sin(ψ), 0, -sin(ψ), cos(ψ), 0, 0, 0, 1)
"Rotation about the y axis (pitch)."
roty(θ::T) where {T<:Real} = SMatrix{3,3,T,9}(cos(θ), 0, -sin(θ), 0, 1, 0, sin(θ), 0, cos(θ))
"Rotation about the x axis (roll)."
rotx(φ::T) where {T<:Real} = SMatrix{3,3,T,9}(1, 0, 0, 0, cos(φ), sin(φ), 0, -sin(φ), cos(φ))
