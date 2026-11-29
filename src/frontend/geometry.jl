# Multi-view geometry: triangulation and RANSAC outlier rejection.

"""
    triangulate(views) -> (Pw, ok)

Linear (DLT) triangulation of one point from `views`, an iterable of
`(R_wc, c_w, ray)` with `ray` the normalised image ray `(x, y, 1)` in camera
coordinates. Uses the 4×4 normal matrix, so it never allocates.
"""
function triangulate(views)
    A = zero(SMatrix{4,4,Float64,16})
    n = 0
    for (R_wc, c_w, ray) in views
        R_cw = R_wc'
        t_cw = -(R_cw * c_w)
        P1 = SVector(R_cw[1, 1], R_cw[1, 2], R_cw[1, 3], t_cw[1])
        P2 = SVector(R_cw[2, 1], R_cw[2, 2], R_cw[2, 3], t_cw[2])
        P3 = SVector(R_cw[3, 1], R_cw[3, 2], R_cw[3, 3], t_cw[3])
        r1 = ray[1] * P3 - P1
        r2 = ray[2] * P3 - P2
        A += r1 * r1' + r2 * r2'
        n += 1
    end
    n < 2 && return zero(SVector{3,Float64}), false
    E = eigen(Symmetric(A))
    X = E.vectors[:, 1]
    abs(X[4]) < 1e-12 && return zero(SVector{3,Float64}), false
    Pw = SVector(X[1], X[2], X[3]) / X[4]
    ok = all(isfinite, Pw)
    for (R_wc, c_w, _) in views   # cheirality
        ok &= (R_wc' * (Pw - c_w))[3] > 0
    end
    return Pw, ok
end

"Parallax angle (radians) between the rays to `Pw` from two camera centres."
function parallax_angle(Pw, c1, c2)
    a, b = normalize(Pw - c1), normalize(Pw - c2)
    return acos(clamp(dot(a, b), -1.0, 1.0))
end

# ---------------------------------------------------------------------------
# Essential matrix RANSAC (normalised eight-point algorithm)

function _essential_8pt(x1, x2, idx)
    M = zero(SMatrix{9,9,Float64,81})
    for k in idx
        a, b = x1[k], x2[k]
        r = SVector(b[1] * a[1], b[1] * a[2], b[1], b[2] * a[1], b[2] * a[2], b[2], a[1], a[2], 1.0)
        M += r * r'
    end
    e = eigen(Symmetric(M)).vectors[:, 1]
    E = SMatrix{3,3,Float64,9}(e[1], e[4], e[7], e[2], e[5], e[8], e[3], e[6], e[9])
    F = svd(E)
    s = (F.S[1] + F.S[2]) / 2
    return F.U * Diagonal(SVector(s, s, 0.0)) * F.Vt
end

@inline function _sampson(E, a, b)
    x1 = SVector(a[1], a[2], 1.0)
    x2 = SVector(b[1], b[2], 1.0)
    Ex1 = E * x1
    Etx2 = E' * x2
    num = dot(x2, Ex1)^2
    den = Ex1[1]^2 + Ex1[2]^2 + Etx2[1]^2 + Etx2[2]^2
    return den > 0 ? num / den : Inf
end

"""
    ransac_essential(x1, x2; thresh, iters=200, confidence=0.99, rng) -> BitVector

Inlier mask of correspondences `x1[k] ↔ x2[k]` (normalised image coordinates)
under an essential-matrix model. `thresh` is the Sampson distance threshold in
normalised units (pixel threshold / focal length). The number of iterations
adapts to the best inlier ratio found (at most `iters`) to reach
`confidence`. Returns all-true when there are fewer than 8 correspondences.
"""
function ransac_essential(x1::AbstractVector, x2::AbstractVector; thresh::Real,
                          iters::Int=200, confidence::Real=0.99, rng=Random.default_rng())
    n = length(x1)
    n < 8 && return trues(n)
    best = falses(n)
    nbest = 0
    mask = falses(n)
    thr² = thresh^2
    idx = MVector{8,Int}(undef)
    budget = iters
    it = 0
    while it < budget
        it += 1
        for k in 1:8   # 8 distinct samples
            while true
                c = rand(rng, 1:n)
                if !(c in view(idx, 1:k-1))
                    idx[k] = c
                    break
                end
            end
        end
        E = _essential_8pt(x1, x2, idx)
        cnt = 0
        for k in 1:n
            mask[k] = _sampson(E, x1[k], x2[k]) < thr²
            cnt += mask[k]
        end
        if cnt > nbest
            nbest = cnt
            best .= mask
            nbest == n && break
            # Iterations needed to draw one all-inlier sample with `confidence`.
            pin = (nbest / n)^8
            need = pin >= 1 ? 1 : ceil(Int, log(1 - confidence) / log1p(-pin))
            budget = min(iters, need)
        end
    end
    # Pure rotation / tiny motion leaves E ill-defined; never reject everything.
    return nbest >= 8 ? best : trues(n)
end
