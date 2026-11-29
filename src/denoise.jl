# Causal, allocation-free IMU cleaning applied before preintegration.
#
# For offline cleaning of recorded IMU logs see the KaosCleaner extension
# (`clean_imu_log`); these filters are the per-sample real-time path.

"""
    StreamingHampel{N}(; k=3.0, min_dev=0.0)

Causal Hampel filter over the last `N` (odd) samples of a 3-axis signal: when
the newest sample deviates from the window median by more than
`max(k · scaled MAD, min_dev)` on some axis, that axis is replaced by the
median. Removes impulse spikes (e.g. packet corruption) without the latency of
a centred window. MADs of short windows are noisy, so set `min_dev` to a few
times the sensor noise to leave ordinary samples untouched.
"""
mutable struct StreamingHampel{N,T}
    buf::MVector{N,SVector{3,T}}
    n::Int
    k::T
    min_dev::T
    rejected::Int
end

function StreamingHampel{N}(; k::Real=3.0, min_dev::Real=0.0, T::Type=Float64) where {N}
    isodd(N) && N >= 3 || throw(ArgumentError("Hampel window must be odd and ≥ 3"))
    return StreamingHampel{N,T}(MVector{N,SVector{3,T}}(ntuple(_ -> zero(SVector{3,T}), N)), 0, T(k), T(min_dev), 0)
end

@inline function _axis_median(buf::MVector{N,SVector{3,T}}, ax::Int) where {N,T}
    s = sort(SVector{N,T}(ntuple(i -> buf[i][ax], Val(N))))
    return s[(N + 1) ÷ 2]
end

@inline function _axis_mad(buf::MVector{N,SVector{3,T}}, ax::Int, m::T) where {N,T}
    s = sort(SVector{N,T}(ntuple(i -> abs(buf[i][ax] - m), Val(N))))
    return T(1.4826) * s[(N + 1) ÷ 2]
end

"""
    filter!(h::StreamingHampel, x::SVector{3}) -> SVector{3}

Push `x` and return its cleaned value.
"""
function Base.filter!(h::StreamingHampel{N,T}, x::SVector{3,T}) where {N,T}
    @inbounds for i in 1:N-1
        h.buf[i] = h.buf[i+1]
    end
    h.buf[N] = x
    h.n += 1
    h.n < N && return x   # window still filling
    y = x
    out = false
    for ax in 1:3
        m = _axis_median(h.buf, ax)
        s = _axis_mad(h.buf, ax, m)
        if abs(x[ax] - m) > max(h.k * s, h.min_dev) && (s > 0 || h.min_dev > 0)
            y = setindex(y, m, ax)
            out = true
        end
    end
    if out
        h.rejected += 1
        h.buf[N] = y      # keep the spike out of later windows
    end
    return y
end

"""
    Biquad3(cutoff_hz, sample_hz)

Second-order Butterworth low-pass filter (direct form II transposed) applied
independently to the 3 axes. Used to suppress rotor-induced vibration well
above the vehicle's motion bandwidth.
"""
mutable struct Biquad3{T}
    b0::T; b1::T; b2::T; a1::T; a2::T
    z1::SVector{3,T}
    z2::SVector{3,T}
    primed::Bool
end

function Biquad3(cutoff_hz::Real, sample_hz::Real; T::Type=Float64)
    0 < cutoff_hz < sample_hz / 2 || throw(ArgumentError("cutoff must lie in (0, Nyquist)"))
    ω = tan(π * cutoff_hz / sample_hz)
    q = sqrt(2.0)
    n = 1 / (1 + q * ω + ω^2)
    b0 = ω^2 * n
    return Biquad3{T}(b0, 2b0, b0, 2(ω^2 - 1) * n, (1 - q * ω + ω^2) * n,
                      zero(SVector{3,T}), zero(SVector{3,T}), false)
end

function Base.filter!(f::Biquad3{T}, x::SVector{3,T}) where {T}
    if !f.primed   # start in steady state at the first sample: no start-up transient
        f.z1 = x * (1 - f.b0)
        f.z2 = x * (f.b2 - f.a2)
        f.primed = true
    end
    y = f.b0 * x + f.z1
    f.z1 = f.b1 * x - f.a1 * y + f.z2
    f.z2 = f.b2 * x - f.a2 * y
    return y
end

"""
    ImuDenoiser(; window=9, k=4.0, gyro_min_dev=0.3, accel_min_dev=3.0,
                cutoff_hz=nothing, sample_hz=nothing, max_gap=0.05)

Per-sample IMU cleaning chain: rejects non-finite or non-monotonic samples,
removes impulse spikes with [`StreamingHampel`](@ref) filters (deviations
below `gyro_min_dev` rad/s / `accel_min_dev` m/s² are never touched) and optionally
low-passes with a [`Biquad3`](@ref) (`cutoff_hz` and `sample_hz` both set).
Gaps longer than `max_gap` seconds are counted as dropouts.
"""
mutable struct ImuDenoiser{N}
    gyro_hampel::StreamingHampel{N,Float64}
    accel_hampel::StreamingHampel{N,Float64}
    gyro_lp::Union{Nothing,Biquad3{Float64}}
    accel_lp::Union{Nothing,Biquad3{Float64}}
    last_t::Float64
    max_gap::Float64
    dropouts::Int
    invalid::Int
end

function ImuDenoiser(; window::Int=9, k::Real=4.0, gyro_min_dev::Real=0.3, accel_min_dev::Real=3.0,
                     cutoff_hz=nothing, sample_hz=nothing, max_gap::Real=0.05)
    lp = cutoff_hz !== nothing && sample_hz !== nothing
    return ImuDenoiser{window}(StreamingHampel{window}(; k, min_dev=gyro_min_dev),
                               StreamingHampel{window}(; k, min_dev=accel_min_dev),
                               lp ? Biquad3(cutoff_hz, sample_hz) : nothing,
                               lp ? Biquad3(cutoff_hz, sample_hz) : nothing,
                               -Inf, Float64(max_gap), 0, 0)
end

"""
    denoise!(d::ImuDenoiser, s::ImuSample) -> Union{Nothing, ImuSample}

Clean one sample; returns `nothing` for samples that must be discarded.
"""
function denoise!(d::ImuDenoiser, s::ImuSample{Float64})
    if !(isfinite(s.t) && all(isfinite, s.gyro) && all(isfinite, s.accel)) || s.t <= d.last_t
        d.invalid += 1
        return nothing
    end
    isfinite(d.last_t) && s.t - d.last_t > d.max_gap && (d.dropouts += 1)
    d.last_t = s.t
    g = filter!(d.gyro_hampel, s.gyro)
    a = filter!(d.accel_hampel, s.accel)
    d.gyro_lp === nothing || (g = filter!(d.gyro_lp, g))
    d.accel_lp === nothing || (a = filter!(d.accel_lp, a))
    return ImuSample{Float64}(s.t, g, a)
end
