# Image primitives: pyramids, Shi-Tomasi corners and pyramidal Lucas-Kanade.
#
# Pixel convention: `uv = (u, v)` with `u` the column and `v` the row, both
# 0-based at pixel centres (OpenCV convention); `img[v+1, u+1]` is pixel (u, v).

"""
    to_gray(img) -> Matrix{Float32}

Convert an image (any `AbstractMatrix` of reals or grayscale colour values)
to a `Float32` matrix. Colour images must be converted to gray first.
"""
to_gray(img::Matrix{Float32}) = img
to_gray(img::AbstractMatrix) = Float32.(img)

"Separable 5-tap binomial blur followed by 2× decimation."
function pyr_down(img::Matrix{Float32})
    h, w = size(img)
    k = (1f0, 4f0, 6f0, 4f0, 1f0) ./ 16f0
    tmp = similar(img)
    @inbounds for x in 1:w, y in 1:h
        s = 0f0
        for (j, kj) in enumerate(k)
            s += kj * img[clamp(y + j - 3, 1, h), x]
        end
        tmp[y, x] = s
    end
    h2, w2 = (h + 1) ÷ 2, (w + 1) ÷ 2
    out = Matrix{Float32}(undef, h2, w2)
    @inbounds for x in 1:w2, y in 1:h2
        xs = 2x - 1
        s = 0f0
        for (j, kj) in enumerate(k)
            s += kj * tmp[2y - 1, clamp(xs + j - 3, 1, w)]
        end
        out[y, x] = s
    end
    return out
end

"Central-difference image gradients `(Ix, Iy)`."
function gradients(img::Matrix{Float32})
    h, w = size(img)
    Ix = similar(img)
    Iy = similar(img)
    @inbounds for x in 1:w, y in 1:h
        Ix[y, x] = (img[y, min(x + 1, w)] - img[y, max(x - 1, 1)]) / 2
        Iy[y, x] = (img[min(y + 1, h), x] - img[max(y - 1, 1), x]) / 2
    end
    return Ix, Iy
end

"""
    ImagePyramid(img, levels)

Gaussian pyramid with per-level gradients; level 1 is full resolution.
"""
struct ImagePyramid
    img::Vector{Matrix{Float32}}
    Ix::Vector{Matrix{Float32}}
    Iy::Vector{Matrix{Float32}}
end

function ImagePyramid(img::AbstractMatrix, levels::Int)
    imgs = [to_gray(img)]
    for _ in 2:levels
        size(imgs[end], 1) < 16 || size(imgs[end], 2) < 16 ? break : push!(imgs, pyr_down(imgs[end]))
    end
    gs = gradients.(imgs)
    return ImagePyramid(imgs, first.(gs), last.(gs))
end

nlevels(p::ImagePyramid) = length(p.img)
Base.size(p::ImagePyramid) = size(p.img[1])

"Bilinear interpolation at 0-based `(u, v)`; clamps at the border."
@inline function bilinear(img::Matrix{Float32}, u::Float32, v::Float32)
    h, w = size(img)
    x = clamp(u + 1f0, 1f0, Float32(w))
    y = clamp(v + 1f0, 1f0, Float32(h))
    x0 = min(floor(Int, x), w - 1)
    y0 = min(floor(Int, y), h - 1)
    ax = x - x0
    ay = y - y0
    @inbounds return (1 - ay) * ((1 - ax) * img[y0, x0] + ax * img[y0, x0+1]) +
                     ay * ((1 - ax) * img[y0+1, x0] + ax * img[y0+1, x0+1])
end

@inline in_image(sz, uv, border) =
    border <= uv[1] <= sz[2] - 1 - border && border <= uv[2] <= sz[1] - 1 - border

# ---------------------------------------------------------------------------
# Shi-Tomasi corners

function _integral(A::Matrix{Float32})
    h, w = size(A)
    S = zeros(Float64, h + 1, w + 1)
    @inbounds for x in 1:w, y in 1:h
        S[y+1, x+1] = A[y, x] + S[y, x+1] + S[y+1, x] - S[y, x]
    end
    return S
end

@inline _boxsum(S, y0, x0, y1, x1) = S[y1+1, x1+1] - S[y0, x1+1] - S[y1+1, x0] + S[y0, x0]

"""
    shi_tomasi(pyr, n; min_dist=20, quality=0.01, block=3, border=10, existing=[])

Up to `n` corners ranked by the minimum eigenvalue of the structure tensor,
at least `min_dist` pixels from each other and from `existing` points.
"""
function shi_tomasi(pyr::ImagePyramid, n::Int; min_dist::Real=20, quality::Real=0.01,
                    block::Int=3, border::Int=10, existing=SVector{2,Float64}[])
    n <= 0 && return SVector{2,Float64}[]
    Ix, Iy = pyr.Ix[1], pyr.Iy[1]
    h, w = size(Ix)
    Sxx = _integral(Ix .* Ix)
    Sxy = _integral(Ix .* Iy)
    Syy = _integral(Iy .* Iy)
    r = block
    b = max(border, r + 1)
    score = zeros(Float32, h, w)
    best = 0f0
    @inbounds for x in b+1:w-b, y in b+1:h-b
        a = _boxsum(Sxx, y - r, x - r, y + r, x + r)
        c = _boxsum(Syy, y - r, x - r, y + r, x + r)
        bb = _boxsum(Sxy, y - r, x - r, y + r, x + r)
        λ = (a + c) / 2 - sqrt(((a - c) / 2)^2 + bb^2)
        score[y, x] = λ
        best = max(best, Float32(λ))
    end
    best <= 0 && return SVector{2,Float64}[]
    thr = quality * best
    cand = Tuple{Float32,Int,Int}[]
    @inbounds for x in b+1:w-b, y in b+1:h-b   # 3×3 non-maximum suppression
        s = score[y, x]
        s > thr || continue
        if s >= score[y-1, x-1] && s >= score[y-1, x] && s >= score[y-1, x+1] &&
           s >= score[y, x-1] && s >= score[y, x+1] &&
           s >= score[y+1, x-1] && s >= score[y+1, x] && s >= score[y+1, x+1]
            push!(cand, (s, y, x))
        end
    end
    sort!(cand; rev=true, by=first)
    # Occupancy grid with cells of size min_dist enforces the spacing.
    cs = max(1, floor(Int, min_dist))
    gw, gh = cld(w, cs), cld(h, cs)
    grid = [SVector{2,Float64}[] for _ in 1:gh, _ in 1:gw]
    md² = Float64(min_dist)^2
    function free(p)
        gx, gy = floor(Int, p[1] / cs) + 1, floor(Int, p[2] / cs) + 1
        for j in max(1, gy - 1):min(gh, gy + 1), i in max(1, gx - 1):min(gw, gx + 1)
            for q in grid[j, i]
                sum(abs2, p - q) < md² && return false
            end
        end
        return true
    end
    place(p) = push!(grid[clamp(floor(Int, p[2] / cs) + 1, 1, gh), clamp(floor(Int, p[1] / cs) + 1, 1, gw)], p)
    foreach(place, existing)
    out = SVector{2,Float64}[]
    for (_, y, x) in cand
        p = SVector(Float64(x - 1), Float64(y - 1))
        free(p) || continue
        push!(out, p)
        place(p)
        length(out) >= n && break
    end
    return out
end

# ---------------------------------------------------------------------------
# Pyramidal Lucas-Kanade (inverse compositional per level)

"""
    KLTParams(; half_window=7, max_iters=30, eps=0.01, min_eig=1e-4)

Settings of [`klt_track`](@ref).
"""
Base.@kwdef struct KLTParams
    half_window::Int = 7
    max_iters::Int = 30
    eps::Float64 = 0.01
    min_eig::Float64 = 1e-4
end

"""
    klt_track(prev, next, p, guess; params) -> (q, ok)

Track pixel `p` from pyramid `prev` into `next`, starting at `guess`.
"""
function klt_track(prev::ImagePyramid, next::ImagePyramid, p::SVector{2,Float64},
                   guess::SVector{2,Float64}=p; params::KLTParams=KLTParams())
    L = min(nlevels(prev), nlevels(next))
    hw = params.half_window
    d = (guess - p) / 2^(L - 1)    # displacement at the coarsest level
    npix = (2hw + 1)^2
    for lvl in L:-1:1
        s = 1 / 2^(lvl - 1)
        I0, Ix, Iy, J = prev.img[lvl], prev.Ix[lvl], prev.Iy[lvl], next.img[lvl]
        pu, pv = Float32(p[1] * s), Float32(p[2] * s)
        # Template Hessian (fixed for the inverse-compositional update).
        gxx = 0.0; gxy = 0.0; gyy = 0.0
        @inbounds for j in -hw:hw, i in -hw:hw
            gx = bilinear(Ix, pu + i, pv + j)
            gy = bilinear(Iy, pu + i, pv + j)
            gxx += gx * gx; gxy += gx * gy; gyy += gy * gy
        end
        det = gxx * gyy - gxy^2
        λmin = ((gxx + gyy) - sqrt((gxx - gyy)^2 + 4gxy^2)) / (2npix)
        (λmin < params.min_eig || det <= 0) && return guess, false
        for _ in 1:params.max_iters
            du, dv = Float32(d[1]), Float32(d[2])
            bx = 0.0; by = 0.0
            @inbounds for j in -hw:hw, i in -hw:hw
                e = bilinear(J, pu + du + i, pv + dv + j) - bilinear(I0, pu + i, pv + j)
                bx += e * bilinear(Ix, pu + i, pv + j)
                by += e * bilinear(Iy, pu + i, pv + j)
            end
            δ = SVector((gyy * bx - gxy * by) / det, (gxx * by - gxy * bx) / det)
            d -= δ
            sum(abs2, δ) < params.eps^2 && break
        end
        lvl > 1 && (d *= 2)
    end
    q = p + d
    ok = all(isfinite, q) && in_image(size(next), q, 0)
    return q, ok
end
