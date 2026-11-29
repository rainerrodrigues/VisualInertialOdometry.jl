# Image primitives: pyramids, Shi-Tomasi corners and pyramidal Lucas-Kanade.
#
# Pixel convention: `uv = (u, v)` with `u` the column and `v` the row, both
# 0-based at pixel centres (OpenCV convention); `img[v+1, u+1]` is pixel (u, v).
#
# Everything that runs per frame writes into preallocated buffers, so a
# steady-state front-end allocates almost nothing.

"""
    to_gray(img) -> Matrix{Float32}

Convert an image (any `AbstractMatrix` of reals or grayscale colour values)
to a `Float32` matrix. Colour images must be converted to gray first.
"""
to_gray(img::Matrix{Float32}) = img
to_gray(img::AbstractMatrix) = Float32.(img)

const BINOMIAL5 = (1f0 / 16, 4f0 / 16, 6f0 / 16, 4f0 / 16, 1f0 / 16)

"Separable 5-tap binomial blur of `img` followed by 2× decimation, into `out` (`tmp` is scratch)."
function pyr_down!(out::Matrix{Float32}, tmp::Matrix{Float32}, img::AbstractMatrix{Float32})
    h, w = size(img)
    h2, w2 = size(out)
    k = BINOMIAL5
    @inbounds for x in 1:w   # vertical pass at every column, decimated rows
        for y in 1:h2
            ys = 2y - 1
            tmp[y, x] = k[1] * img[max(ys - 2, 1), x] + k[2] * img[max(ys - 1, 1), x] + k[3] * img[ys, x] +
                        k[4] * img[min(ys + 1, h), x] + k[5] * img[min(ys + 2, h), x]
        end
    end
    @inbounds for x in 1:w2  # horizontal pass, decimated columns
        xs = 2x - 1
        c1, c2, c4, c5 = max(xs - 2, 1), max(xs - 1, 1), min(xs + 1, w), min(xs + 2, w)
        @simd for y in 1:h2
            out[y, x] = k[1] * tmp[y, c1] + k[2] * tmp[y, c2] + k[3] * tmp[y, xs] + k[4] * tmp[y, c4] + k[5] * tmp[y, c5]
        end
    end
    return out
end
pyr_down(img::Matrix{Float32}) =
    pyr_down!(Matrix{Float32}(undef, (size(img, 1) + 1) ÷ 2, (size(img, 2) + 1) ÷ 2),
              Matrix{Float32}(undef, (size(img, 1) + 1) ÷ 2, size(img, 2)), img)

"Central-difference image gradients written into `Ix`, `Iy`."
function gradients!(Ix::Matrix{Float32}, Iy::Matrix{Float32}, img::AbstractMatrix{Float32})
    h, w = size(img)
    @inbounds for x in 1:w
        xl, xr = max(x - 1, 1), min(x + 1, w)
        @simd for y in 2:h-1
            Ix[y, x] = (img[y, xr] - img[y, xl]) / 2
            Iy[y, x] = (img[y+1, x] - img[y-1, x]) / 2
        end
        Ix[1, x] = (img[1, xr] - img[1, xl]) / 2
        Ix[h, x] = (img[h, xr] - img[h, xl]) / 2
        Iy[1, x] = (img[2, x] - img[1, x]) / 2
        Iy[h, x] = (img[h, x] - img[h-1, x]) / 2
    end
    return Ix, Iy
end
gradients(img::Matrix{Float32}) = gradients!(similar(img), similar(img), img)

"""
    ImagePyramid(img, levels)

Gaussian pyramid with per-level gradients; level 1 is full resolution.
Rebuild in place with [`build_pyramid!`](@ref) to reuse its memory.
"""
struct ImagePyramid
    img::Vector{Matrix{Float32}}
    Ix::Vector{Matrix{Float32}}
    Iy::Vector{Matrix{Float32}}
    tmp::Vector{Matrix{Float32}}
end

ImagePyramid() = ImagePyramid(Matrix{Float32}[], Matrix{Float32}[], Matrix{Float32}[], Matrix{Float32}[])
ImagePyramid(img::AbstractMatrix, levels::Int) = build_pyramid!(ImagePyramid(), img, levels)

function _level_sizes(h, w, levels)
    sz = [(h, w)]
    while length(sz) < levels && sz[end][1] >= 16 && sz[end][2] >= 16
        push!(sz, ((sz[end][1] + 1) ÷ 2, (sz[end][2] + 1) ÷ 2))
    end
    return sz
end

"""
    build_pyramid!(pyr, img, levels) -> pyr

Fill `pyr` from `img`, reusing its buffers when the image size is unchanged.
"""
function build_pyramid!(pyr::ImagePyramid, img::AbstractMatrix, levels::Int)
    sz = _level_sizes(size(img)..., levels)
    if length(pyr.img) != length(sz) || any(size(pyr.img[l]) != sz[l] for l in eachindex(sz))
        for v in (pyr.img, pyr.Ix, pyr.Iy, pyr.tmp)
            empty!(v)
        end
        for (l, (h, w)) in enumerate(sz)
            push!(pyr.img, Matrix{Float32}(undef, h, w))
            push!(pyr.Ix, Matrix{Float32}(undef, h, w))
            push!(pyr.Iy, Matrix{Float32}(undef, h, w))
            l > 1 && push!(pyr.tmp, Matrix{Float32}(undef, h, sz[l-1][2]))
        end
    end
    copyto!(pyr.img[1], img)   # converts element type as needed
    for l in 2:length(sz)
        pyr_down!(pyr.img[l], pyr.tmp[l-1], pyr.img[l-1])
    end
    for l in eachindex(sz)
        gradients!(pyr.Ix[l], pyr.Iy[l], pyr.img[l])
    end
    return pyr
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

"""
    CornerWorkspace()

Reusable buffers for [`shi_tomasi`](@ref): structure-tensor sums, the
response map, candidates and the spacing grid.
"""
mutable struct CornerWorkspace
    sxx::Matrix{Float32}
    sxy::Matrix{Float32}
    syy::Matrix{Float32}
    score::Matrix{Float32}
    colxx::Vector{Float32}
    colxy::Vector{Float32}
    colyy::Vector{Float32}
    cand::Vector{Tuple{Float32,Int32,Int32}}
    grid::Matrix{Int32}
    pts::Vector{SVector{2,Float64}}
end
CornerWorkspace() = CornerWorkspace(zeros(Float32, 0, 0), zeros(Float32, 0, 0), zeros(Float32, 0, 0),
                                    zeros(Float32, 0, 0), Float32[], Float32[], Float32[],
                                    Tuple{Float32,Int32,Int32}[], zeros(Int32, 0, 0), SVector{2,Float64}[])

function _resize_ws!(ws::CornerWorkspace, h, w)
    if size(ws.score) != (h, w)
        ws.sxx = zeros(Float32, h, w); ws.sxy = zeros(Float32, h, w); ws.syy = zeros(Float32, h, w)
        ws.score = zeros(Float32, h, w)
        resize!(ws.colxx, h); resize!(ws.colxy, h); resize!(ws.colyy, h)
    end
    return ws
end

"""
Minimum-eigenvalue response of the structure tensor summed over
`(2r+1)²` windows, via separable running box sums (O(1) per pixel).
"""
function min_eig_response!(ws::CornerWorkspace, Ix::Matrix{Float32}, Iy::Matrix{Float32}, r::Int, b::Int)
    h, w = size(Ix)
    _resize_ws!(ws, h, w)
    sxx, sxy, syy = ws.sxx, ws.sxy, ws.syy
    # Vertical running sums of the gradient products (columns are contiguous).
    @inbounds for x in 1:w
        axx = 0f0; axy = 0f0; ayy = 0f0
        for y in 1:min(2r + 1, h)
            gx, gy = Ix[y, x], Iy[y, x]
            axx += gx * gx; axy += gx * gy; ayy += gy * gy
        end
        for y in r+1:h-r
            sxx[y, x] = axx; sxy[y, x] = axy; syy[y, x] = ayy
            if y + r + 1 <= h
                gx, gy = Ix[y+r+1, x], Iy[y+r+1, x]
                ox, oy = Ix[y-r, x], Iy[y-r, x]
                axx += gx * gx - ox * ox; axy += gx * gy - ox * oy; ayy += gy * gy - oy * oy
            end
        end
    end
    # Horizontal running sums, one column vector at a time, then the response.
    cxx, cxy, cyy = ws.colxx, ws.colxy, ws.colyy
    fill!(cxx, 0f0); fill!(cxy, 0f0); fill!(cyy, 0f0)
    score = ws.score
    fill!(score, 0f0)
    best = 0f0
    @inbounds for x in 1:min(2r + 1, w), y in 1:h
        cxx[y] += sxx[y, x]; cxy[y] += sxy[y, x]; cyy[y] += syy[y, x]
    end
    @inbounds for x in r+1:w-r
        if b < x <= w - b
            for y in b+1:h-b
                a, c, bb = cxx[y], cyy[y], cxy[y]
                λ = (a + c) / 2 - sqrt(((a - c) / 2)^2 + bb^2)
                score[y, x] = λ
                best = max(best, λ)
            end
        end
        if x + r + 1 <= w
            @simd for y in 1:h
                cxx[y] += sxx[y, x+r+1] - sxx[y, x-r]
                cxy[y] += sxy[y, x+r+1] - sxy[y, x-r]
                cyy[y] += syy[y, x+r+1] - syy[y, x-r]
            end
        end
    end
    return best
end

"""
    shi_tomasi(pyr, n; min_dist=20, quality=0.01, block=3, border=10, existing=[], ws)

Up to `n` corners ranked by the minimum eigenvalue of the structure tensor,
at least `min_dist` pixels from each other and from `existing` points.
Pass a [`CornerWorkspace`](@ref) as `ws` to avoid per-call allocation (the
returned vector is then `ws.pts`, overwritten by the next call).
"""
function shi_tomasi(pyr::ImagePyramid, n::Int; min_dist::Real=20, quality::Real=0.01,
                    block::Int=3, border::Int=10, existing=SVector{2,Float64}[],
                    ws::CornerWorkspace=CornerWorkspace())
    out = empty!(ws.pts)
    n <= 0 && return out
    Ix, Iy = pyr.Ix[1], pyr.Iy[1]
    h, w = size(Ix)
    b = max(border, block + 1)
    best = min_eig_response!(ws, Ix, Iy, block, b)
    best <= 0 && return out
    score = ws.score
    thr = Float32(quality) * best
    cand = empty!(ws.cand)
    @inbounds for x in b+1:w-b, y in b+1:h-b   # 3×3 non-maximum suppression
        s = score[y, x]
        s > thr || continue
        if s >= score[y-1, x-1] && s >= score[y-1, x] && s >= score[y-1, x+1] &&
           s >= score[y, x-1] && s >= score[y, x+1] &&
           s >= score[y+1, x-1] && s >= score[y+1, x] && s >= score[y+1, x+1]
            push!(cand, (s, Int32(y), Int32(x)))
        end
    end
    sort!(cand; rev=true, by=first)
    # Spacing grid: cells of size min_dist hold the index of one point each
    # (negative indices are `existing` points).
    cs = max(1.0, Float64(min_dist))
    gh, gw = ceil(Int, h / cs), ceil(Int, w / cs)
    size(ws.grid) == (gh, gw) || (ws.grid = zeros(Int32, gh, gw))
    grid = fill!(ws.grid, 0)
    md² = Float64(min_dist)^2
    cell(p) = (clamp(floor(Int, p[2] / cs) + 1, 1, gh), clamp(floor(Int, p[1] / cs) + 1, 1, gw))
    getp(i) = i > 0 ? out[i] : existing[-i]
    function free(p)
        cy, cx = cell(p)
        @inbounds for j in max(1, cy - 1):min(gh, cy + 1), i in max(1, cx - 1):min(gw, cx + 1)
            q = grid[j, i]
            q != 0 && sum(abs2, p - getp(q)) < md² && return false
        end
        return true
    end
    for (k, p) in enumerate(existing)
        grid[cell(p)...] = -k
    end
    for (_, y, x) in cand
        p = SVector(Float64(x - 1), Float64(y - 1))
        free(p) || continue
        push!(out, p)
        grid[cell(p)...] = length(out)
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

"Per-task scratch for KLT: template intensities and gradients."
struct KLTBuffer
    T::Vector{Float32}
    gx::Vector{Float32}
    gy::Vector{Float32}
end
KLTBuffer(p::KLTParams) = (n = (2p.half_window + 1)^2; KLTBuffer(zeros(Float32, n), zeros(Float32, n), zeros(Float32, n)))

"""
Sample a `(2hw+1)²` patch centred at `(u, v)` into `dst`. All pixels of the
patch share the same sub-pixel weights; the fast path skips per-pixel
clamping when the patch lies inside the image.
"""
@inline function _sample_patch!(dst::Vector{Float32}, img::Matrix{Float32}, u::Float32, v::Float32, hw::Int)
    h, w = size(img)
    x0f, y0f = floor(u), floor(v)
    if x0f - hw >= 0 && y0f - hw >= 0 && x0f + hw + 1 <= w - 1 && y0f + hw + 1 <= h - 1
        ax, ay = u - x0f, v - y0f
        w00 = (1 - ax) * (1 - ay); w01 = ax * (1 - ay); w10 = (1 - ax) * ay; w11 = ax * ay
        xb, yb = Int(x0f) + 1, Int(y0f) + 1
        k = 0
        @inbounds for j in -hw:hw
            yy = yb + j
            @simd for i in -hw:hw
                xx = xb + i
                dst[k + i + hw + 1] = w00 * img[yy, xx] + w01 * img[yy, xx+1] + w10 * img[yy+1, xx] + w11 * img[yy+1, xx+1]
            end
            k += 2hw + 1
        end
    else
        k = 0
        @inbounds for j in -hw:hw, i in -hw:hw
            dst[k += 1] = bilinear(img, u + i, v + j)
        end
    end
    return dst
end

"""
    klt_track(prev, next, p, guess=p; params, buf) -> (q, ok)

Track pixel `p` from pyramid `prev` into `next`, starting at `guess`. Pass a
[`KLTBuffer`](@ref) as `buf` when calling in a loop.
"""
function klt_track(prev::ImagePyramid, next::ImagePyramid, p::SVector{2,Float64},
                   guess::SVector{2,Float64}=p; params::KLTParams=KLTParams(),
                   buf::KLTBuffer=KLTBuffer(params))
    L = min(nlevels(prev), nlevels(next))
    hw = params.half_window
    npix = (2hw + 1)^2
    T, GX, GY = buf.T, buf.gx, buf.gy
    d = (guess - p) / 2^(L - 1)    # displacement at the coarsest level
    for lvl in L:-1:1
        s = 1 / 2^(lvl - 1)
        pu, pv = Float32(p[1] * s), Float32(p[2] * s)
        _sample_patch!(T, prev.img[lvl], pu, pv, hw)
        _sample_patch!(GX, prev.Ix[lvl], pu, pv, hw)
        _sample_patch!(GY, prev.Iy[lvl], pu, pv, hw)
        gxx = 0.0; gxy = 0.0; gyy = 0.0
        @inbounds @simd for k in 1:npix
            gxx += GX[k] * GX[k]; gxy += GX[k] * GY[k]; gyy += GY[k] * GY[k]
        end
        det = gxx * gyy - gxy^2
        λmin = ((gxx + gyy) - sqrt((gxx - gyy)^2 + 4gxy^2)) / (2npix)
        (λmin < params.min_eig || det <= 0) && return guess, false
        J = next.img[lvl]
        h, w = size(J)
        for _ in 1:params.max_iters
            u, v = pu + Float32(d[1]), pv + Float32(d[2])
            (-hw <= u <= w + hw && -hw <= v <= h + hw) || return guess, false
            x0f, y0f = floor(u), floor(v)
            bx = 0.0; by = 0.0
            if x0f - hw >= 0 && y0f - hw >= 0 && x0f + hw + 1 <= w - 1 && y0f + hw + 1 <= h - 1
                ax, ay = u - x0f, v - y0f
                w00 = (1 - ax) * (1 - ay); w01 = ax * (1 - ay); w10 = (1 - ax) * ay; w11 = ax * ay
                xb, yb = Int(x0f) + 1, Int(y0f) + 1
                k = 0
                @inbounds for j in -hw:hw
                    yy = yb + j
                    @simd for i in -hw:hw
                        xx = xb + i
                        kk = k + i + hw + 1
                        e = w00 * J[yy, xx] + w01 * J[yy, xx+1] + w10 * J[yy+1, xx] + w11 * J[yy+1, xx+1] - T[kk]
                        bx += e * GX[kk]; by += e * GY[kk]
                    end
                    k += 2hw + 1
                end
            else
                k = 0
                @inbounds for j in -hw:hw, i in -hw:hw
                    k += 1
                    e = bilinear(J, u + i, v + j) - T[k]
                    bx += e * GX[k]; by += e * GY[k]
                end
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
