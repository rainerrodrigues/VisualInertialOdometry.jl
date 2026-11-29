# Lock-free single-producer / single-consumer ring buffer for sensor streams.

"""
    SPSCRing{T}(capacity)

Bounded lock-free ring buffer for exactly one producer task and one consumer
task (e.g. an IMU driver thread feeding the estimator). `capacity` is rounded
up to a power of two. Pushing and popping never allocate for `isbits` `T`.
"""
mutable struct SPSCRing{T}
    data::Vector{T}
    mask::Int
    head::Threads.Atomic{Int}   # total number of items written (producer-owned)
    tail::Threads.Atomic{Int}   # total number of items read (consumer-owned)
    dropped::Threads.Atomic{Int}
end

function SPSCRing{T}(capacity::Integer) where {T}
    capacity > 0 || throw(ArgumentError("capacity must be positive"))
    n = nextpow(2, capacity)
    return SPSCRing{T}(Vector{T}(undef, n), n - 1, Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
                       Threads.Atomic{Int}(0))
end

Base.length(r::SPSCRing) = r.head[] - r.tail[]
Base.isempty(r::SPSCRing) = length(r) == 0
capacity(r::SPSCRing) = length(r.data)

"""
    trypush!(r, x) -> Bool

Append `x`; returns `false` (and counts a drop) when the buffer is full.
Producer side only.
"""
@inline function trypush!(r::SPSCRing{T}, x) where {T}
    h = r.head[]
    if h - r.tail[] >= length(r.data)
        Threads.atomic_add!(r.dropped, 1)
        return false
    end
    @inbounds r.data[(h & r.mask) + 1] = convert(T, x)
    r.head[] = h + 1     # publish after the write
    return true
end

"""
    trypop!(r) -> Union{Nothing, T}

Remove and return the oldest item, or `nothing` when empty. Consumer side only.
"""
@inline function trypop!(r::SPSCRing{T}) where {T}
    t = r.tail[]
    t == r.head[] && return nothing
    @inbounds x = r.data[(t & r.mask) + 1]
    r.tail[] = t + 1
    return x
end

"""
    peek_oldest(r) -> Union{Nothing, T}

The oldest item without removing it. Consumer side only.
"""
@inline function peek_oldest(r::SPSCRing{T}) where {T}
    t = r.tail[]
    t == r.head[] && return nothing
    @inbounds return r.data[(t & r.mask) + 1]
end

"Number of items rejected because the buffer was full."
dropped(r::SPSCRing) = r.dropped[]
