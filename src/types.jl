# Zero-allocation state and sensor types.

"Gravity vector in the world frame (z up), m/s²."
const GRAVITY = SVector(0.0, 0.0, -9.81)

# ---------------------------------------------------------------------------
# Rigid transforms stored as 4×4 homogeneous matrices

"Build the homogeneous transform `[R t; 0 1]`."
@inline make_pose(R::StaticMatrix{3,3,T}, t::StaticVector{3,T}) where {T} =
    SMatrix{4,4,T,16}(R[1, 1], R[2, 1], R[3, 1], 0, R[1, 2], R[2, 2], R[3, 2], 0,
                      R[1, 3], R[2, 3], R[3, 3], 0, t[1], t[2], t[3], 1)

"Rotation block of a homogeneous transform."
@inline rotation(T::StaticMatrix{4,4}) = T[SOneTo(3), SOneTo(3)]
"Translation block of a homogeneous transform."
@inline translation(T::StaticMatrix{4,4}) = T[SOneTo(3), 4]

"Inverse of a rigid homogeneous transform."
@inline function inv_pose(T::StaticMatrix{4,4})
    R = rotation(T)
    return make_pose(R', -(R' * translation(T)))
end

# ---------------------------------------------------------------------------
# Camera rigs: multiple dispatch on the rig type selects the front-end.

"""
    AbstractCameraRig

Supertype of all camera configurations. Each rig exposes its individual
pinhole cameras through [`cameras`](@ref); the back-end only sees
`(camera index, pixel)` observations, so new rigs need only a front-end method.
"""
abstract type AbstractCameraRig end

"""
    MonoCam(K, T_bc[, D])

Pinhole camera with intrinsics `K`, camera-to-IMU extrinsics `T_bc` (maps
camera-frame points into the IMU/body frame) and optional radial-tangential
distortion `D = (k1, k2, p1, p2)` (OpenCV / Kalibr `radtan`). The front-end
tracks on raw images and emits undistorted pixels, so the back-end only
sees the pinhole model.
"""
struct MonoCam{T} <: AbstractCameraRig
    K::SMatrix{3,3,T,9}          # Intrinsics
    T_bc::SMatrix{4,4,T,16}      # Camera-to-IMU extrinsics
    D::SVector{4,T}              # Radial-tangential distortion (k1, k2, p1, p2)
end
MonoCam{T}(K::SMatrix{3,3,T,9}, T_bc::SMatrix{4,4,T,16}) where {T} = MonoCam{T}(K, T_bc, zero(SVector{4,T}))
MonoCam(K::SMatrix{3,3,T,9}, T_bc::SMatrix{4,4,T,16}) where {T} = MonoCam{T}(K, T_bc)

"""
    MonoCam(fx, fy, cx, cy; T_bc=I, dist=(0, 0, 0, 0))

Convenience constructor from focal lengths, principal point and
radial-tangential distortion coefficients.
"""
function MonoCam(fx::Real, fy::Real, cx::Real, cy::Real; T_bc=SMatrix{4,4,Float64,16}(I), dist=(0, 0, 0, 0))
    K = SMatrix{3,3,Float64,9}(fx, 0, 0, 0, fy, 0, cx, cy, 1)
    return MonoCam{Float64}(K, SMatrix{4,4,Float64,16}(T_bc), SVector{4,Float64}(dist))
end

"Whether the camera has non-zero distortion coefficients."
has_distortion(c::MonoCam) = any(!iszero, c.D)

"""
    StereoCam(left, right, baseline)

Stereo pair. `right.T_bc` carries the full right-camera extrinsics;
`baseline` is kept for depth-range heuristics.
"""
struct StereoCam{T} <: AbstractCameraRig
    left::MonoCam{T}
    right::MonoCam{T}
    baseline::T
end

"""
    StereoCam(left, baseline)

Rectified stereo pair whose right camera sits `baseline` metres along the
left camera's +x axis with identical intrinsics.
"""
function StereoCam(left::MonoCam{T}, baseline::Real) where {T}
    T_lr = make_pose(SMatrix{3,3,T,9}(I), SVector{3,T}(baseline, 0, 0))
    right = MonoCam{T}(left.K, left.T_bc * T_lr, left.D)
    return StereoCam{T}(left, right, T(baseline))
end

"""
    ThermalRGBCam(rgb, thermal, T_rgb_th)

Cross-spectral rig. `thermal.T_bc` must equal `rgb.T_bc * T_rgb_th`; use
[`ThermalRGBCam(rgb, K_th, T_rgb_th)`](@ref) to have it derived.
"""
struct ThermalRGBCam{T} <: AbstractCameraRig
    rgb::MonoCam{T}
    thermal::MonoCam{T}
    T_rgb_th::SMatrix{4,4,T,16}  # Cross-spectral extrinsics (thermal → rgb)
end

function ThermalRGBCam(rgb::MonoCam{T}, K_th::SMatrix{3,3,T,9}, T_rgb_th::SMatrix{4,4,T,16}) where {T}
    return ThermalRGBCam{T}(rgb, MonoCam{T}(K_th, rgb.T_bc * T_rgb_th), T_rgb_th)
end

"""
    cameras(rig) -> Tuple{Vararg{MonoCam}}

The individual pinhole cameras of a rig; an observation's camera index
refers to a position in this tuple.
"""
cameras(c::MonoCam) = (c,)
cameras(c::StereoCam) = (c.left, c.right)
cameras(c::ThermalRGBCam) = (c.rgb, c.thermal)

# ---------------------------------------------------------------------------
# Navigation state

"""
    NavState(R, p, v, bg, ba)

Body (IMU) state: orientation `R` (body → world), position `p` and velocity
`v` in the world frame, gyroscope bias `bg` and accelerometer bias `ba`.

Its 15-dimensional tangent space is ordered `[δφ, δp, δv, δbg, δba]`, with
the rotation perturbed on the right: `R ⊞ δφ = R Exp(δφ)`.
"""
struct NavState{T}
    R::SMatrix{3,3,T,9}          # Rotation on SO(3)
    p::SVector{3,T}              # Position in World frame
    v::SVector{3,T}              # Velocity in World frame
    bg::SVector{3,T}             # Gyroscope bias
    ba::SVector{3,T}             # Accelerometer bias
end

function NavState{T}(; R=SMatrix{3,3,T,9}(I), p=zero(SVector{3,T}), v=zero(SVector{3,T}),
                     bg=zero(SVector{3,T}), ba=zero(SVector{3,T})) where {T}
    return NavState{T}(R, p, v, bg, ba)
end
NavState(; kwargs...) = NavState{Float64}(; kwargs...)

const STATE_DIM = 15

@inline _seg(δ::StaticVector, ::Val{o}) where {o} = SVector(δ[o+1], δ[o+2], δ[o+3])

"""
    retract(x, δ) -> NavState

The retraction `x ⊞ δ` on `SO(3) × ℝ¹²`.
"""
@inline function retract(x::NavState, δ::StaticVector{15})
    return NavState(x.R * so3_exp(_seg(δ, Val(0))), x.p + _seg(δ, Val(3)), x.v + _seg(δ, Val(6)),
                    x.bg + _seg(δ, Val(9)), x.ba + _seg(δ, Val(12)))
end

"""
    local_coords(x, y) -> SVector{15}

The inverse retraction `y ⊟ x`, so that `retract(x, local_coords(x, y)) ≈ y`.
"""
@inline function local_coords(x::NavState, y::NavState)
    φ = so3_log(x.R' * y.R)
    return vcat(φ, y.p - x.p, y.v - x.v, y.bg - x.bg, y.ba - x.ba)
end

"The pose of the body as a 4×4 homogeneous transform (body → world)."
pose_matrix(x::NavState) = make_pose(x.R, x.p)

function Base.show(io::IO, x::NavState)
    print(io, "NavState(p=", round.(x.p; digits=3), ", v=", round.(x.v; digits=3),
          ", rpy°=", round.(rad2deg.(rpy(x.R)); digits=2), ")")
end

"Roll, pitch, yaw (ZYX convention) of a rotation matrix, in radians."
function rpy(R::StaticMatrix{3,3})
    pitch = -asin(clamp(R[3, 1], -1, 1))
    roll = atan(R[3, 2], R[3, 3])
    yaw = atan(R[2, 1], R[1, 1])
    return SVector(roll, pitch, yaw)
end

# ---------------------------------------------------------------------------
# IMU measurements and noise model

"""
    ImuSample(t, gyro, accel)

One IMU reading at time `t` (seconds): angular rate (rad/s) and specific force
(m/s²), both in the body frame.
"""
struct ImuSample{T}
    t::Float64
    gyro::SVector{3,T}
    accel::SVector{3,T}
end
ImuSample(t::Real, g::AbstractVector, a::AbstractVector) =
    ImuSample{Float64}(Float64(t), SVector{3,Float64}(g), SVector{3,Float64}(a))

"""
    ImuNoise(; σ_g, σ_a, σ_bg, σ_ba)

Continuous-time IMU noise densities: white noise of the gyro (rad/s/√Hz) and
accelerometer (m/s²/√Hz), and the random walks of their biases
(rad/s²/√Hz, m/s³/√Hz). Defaults follow common VINS settings for a
consumer MEMS IMU on a UAV.
"""
Base.@kwdef struct ImuNoise
    σ_g::Float64 = 4e-3
    σ_a::Float64 = 8e-2
    σ_bg::Float64 = 2e-5
    σ_ba::Float64 = 4e-4
end
