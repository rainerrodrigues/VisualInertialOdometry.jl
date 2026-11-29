# Factor linearisation, Schur-complement Levenberg-Marquardt and marginalisation.
#
# All costs are ½ rᵀ Ω r. Jacobians are taken with ForwardDiff with respect to
# tangent-space perturbations (`x ⊞ δ`) at δ = 0, so they are exact for the
# residuals as written and need no hand derivation.

"Pseudo-inverse of a symmetric positive semi-definite matrix."
function psd_pinv(A::Symmetric; rtol::Real=1e-12)
    E = eigen(A)
    λmax = maximum(abs, E.values; init=0.0)
    inv_λ = map(λ -> λ > rtol * λmax ? 1 / λ : 0.0, E.values)
    return E.vectors * Diagonal(inv_λ) * E.vectors'
end

function psd_pinv(A::SMatrix{3,3,Float64,9}; rtol::Real=1e-12)
    E = eigen(Symmetric(A))
    λmax = maximum(abs, E.values)
    inv_λ = map(λ -> λ > rtol * λmax ? 1 / λ : 0.0, E.values)
    return E.vectors * Diagonal(inv_λ) * E.vectors'
end

@inline _blk(a::Int) = (STATE_DIM * (a - 1) + 1):(STATE_DIM * a)
@inline _pose_blk(a::Int) = (STATE_DIM * (a - 1) + 1):(STATE_DIM * (a - 1) + 6)

# ---------------------------------------------------------------------------
# IMU factor

"Residual and 15×30 Jacobian of the IMU factor between `xi` and `xj`."
function imu_linearize(xi::NavState{Float64}, xj::NavState{Float64}, pim::PreintegratedIMU{Float64})
    f(δ) = imu_residual(retract(xi, δ[SVector{15}(1:15)]), retract(xj, δ[SVector{15}(16:30)]), pim)
    δ0 = zero(SVector{30,Float64})
    return imu_residual(xi, xj, pim), ForwardDiff.jacobian(f, δ0)
end

# ---------------------------------------------------------------------------
# Visual reprojection factor

"Whitened reprojection residual of landmark `P` seen by `cam` from body pose `x`."
@inline function reproj_residual(cam::MonoCam, x::NavState, P::StaticVector{3}, uv, inv_σ)
    return (project(cam, world_to_camera(cam, x.R, x.p, P)) - uv) * inv_σ
end

"Residual and 2×9 Jacobian (`[δφ, δp, δP]`) of a reprojection factor."
function reproj_linearize(cam::MonoCam, x::NavState{Float64}, P::SVector{3,Float64}, uv, inv_σ)
    function f(z)
        R = x.R * so3_exp(SVector(z[1], z[2], z[3]))
        p = x.p + SVector(z[4], z[5], z[6])
        Pz = P + SVector(z[7], z[8], z[9])
        return (project(cam, world_to_camera(cam, R, p, Pz)) - uv) * inv_σ
    end
    z0 = zero(SVector{9,Float64})
    return reproj_residual(cam, x, P, uv, inv_σ), ForwardDiff.jacobian(f, z0)
end

"Huber cost and IRLS weight of a whitened residual norm `e`."
@inline huber(e, k) = e <= k ? (e^2 / 2, 1.0) : (k * (e - k / 2), k / e)

# ---------------------------------------------------------------------------
# Cost evaluation

function _prior_terms(sw::SlidingWindowSmoother, states)
    pr = sw.prior
    pr === nothing && return 0.0, Int[], Float64[], SMatrix{3,3,Float64,9}[]
    idx = Int[]
    δ = Float64[]
    Jφ = SMatrix{3,3,Float64,9}[]
    for (k, id) in enumerate(pr.ids)
        a = kf_index(sw, id)
        a === nothing && error("prior refers to keyframe $id, which left the window")
        d = local_coords(pr.xlin[k], states[a])
        push!(idx, a)
        append!(δ, d)
        push!(Jφ, right_jacobian_inv(d[SOneTo(3)]))
    end
    cost = dot(pr.g, δ) + dot(δ, pr.H * δ) / 2
    return cost, idx, δ, Jφ
end

"""
    total_cost(sw, states, points) -> Float64

Robust objective at the given keyframe states and landmark positions
(`points[i]` belongs to `lms[i]` of [`active_landmarks`](@ref)).
"""
function total_cost(sw::SlidingWindowSmoother, states, lms, points)
    c, = _prior_terms(sw, states)
    for a in 2:length(states)
        pim = sw.kfs[a].pim
        r = imu_residual(states[a-1], states[a], pim)
        c += dot(r, imu_information(pim, sw.noise) * r) / 2
    end
    inv_σ = 1 / sw.params.σ_px
    k = sw.params.huber_px * inv_σ
    for (lm, P) in zip(lms, points), o in lm.obs
        a = kf_index(sw, o.kf)
        cam = sw.cams[o.cam]
        Pc = world_to_camera(cam, states[a].R, states[a].p, P)
        if Pc[3] <= sw.params.min_depth
            c += k * 10    # constant penalty: treated as an outlier
            continue
        end
        c += huber(norm(reproj_residual(cam, states[a], P, o.uv, inv_σ)), k)[1]
    end
    return c
end

# ---------------------------------------------------------------------------
# Normal equations with landmarks eliminated by the Schur complement

"Per-landmark blocks needed for the Schur complement and back-substitution."
struct LandmarkBlock
    Hll::SMatrix{3,3,Float64,9}
    gl::SVector{3,Float64}
    W::Vector{Tuple{Int,SMatrix{6,3,Float64,18}}}   # (keyframe index, H_pose,l)
end

"""
    build_system(sw, states, lms, points) -> (H, g, blocks)

Gauss-Newton system over all factors, before landmark elimination.
`H` and `g` cover the keyframe states; `blocks` hold each landmark's part.
"""
function build_system(sw::SlidingWindowSmoother, states, lms, points; imu_pairs=2:length(states),
                      include_prior::Bool=true)
    n = length(states)
    D = STATE_DIM * n
    H = zeros(D, D)
    g = zeros(D)

    if include_prior && sw.prior !== nothing
        pr = sw.prior
        _, idx, δ, Jφ = _prior_terms(sw, states)
        m = length(idx)
        J = Matrix{Float64}(I, STATE_DIM * m, STATE_DIM * m)
        for k in 1:m
            J[_blk(k)[1:3], _blk(k)[1:3]] .= Jφ[k]
        end
        Hp = J' * pr.H * J
        gp = J' * (pr.g + pr.H * δ)
        for (k1, a1) in enumerate(idx)
            g[_blk(a1)] .+= gp[_blk(k1)]
            for (k2, a2) in enumerate(idx)
                H[_blk(a1), _blk(a2)] .+= Hp[_blk(k1), _blk(k2)]
            end
        end
    end

    for a in imu_pairs
        pim = sw.kfs[a].pim
        r, J = imu_linearize(states[a-1], states[a], pim)
        Ω = imu_information(pim, sw.noise)
        JtΩ = J' * Ω
        Hf = JtΩ * J
        gf = JtΩ * r
        ia, ib = _blk(a - 1), _blk(a)
        @views begin
            H[ia, ia] .+= Hf[SOneTo(15), SOneTo(15)]
            H[ia, ib] .+= Hf[SOneTo(15), SVector{15}(16:30)]
            H[ib, ia] .+= Hf[SVector{15}(16:30), SOneTo(15)]
            H[ib, ib] .+= Hf[SVector{15}(16:30), SVector{15}(16:30)]
            g[ia] .+= gf[SOneTo(15)]
            g[ib] .+= gf[SVector{15}(16:30)]
        end
    end

    inv_σ = 1 / sw.params.σ_px
    k = sw.params.huber_px * inv_σ
    blocks = Vector{LandmarkBlock}(undef, length(lms))
    for (i, (lm, P)) in enumerate(zip(lms, points))
        Hll = zero(SMatrix{3,3,Float64,9})
        gl = zero(SVector{3,Float64})
        W = Tuple{Int,SMatrix{6,3,Float64,18}}[]
        for o in lm.obs
            a = kf_index(sw, o.kf)
            cam = sw.cams[o.cam]
            world_to_camera(cam, states[a].R, states[a].p, P)[3] <= sw.params.min_depth && continue
            r, J = reproj_linearize(cam, states[a], P, o.uv, inv_σ)
            _, w = huber(norm(r), k)
            Jx = J[:, SOneTo(6)]
            Jl = J[:, SVector(7, 8, 9)]
            ip = _pose_blk(a)
            @views H[ip, ip] .+= w * (Jx' * Jx)
            @views g[ip] .+= w * (Jx' * r)
            Hll += w * (Jl' * Jl)
            gl += w * (Jl' * r)
            push!(W, (a, w * (Jx' * Jl)))
        end
        blocks[i] = LandmarkBlock(Hll, gl, W)
    end
    return H, g, blocks
end

"""
    schur_landmarks!(H, g, blocks, λ) -> Vector{SMatrix{3,3}}

Eliminate the landmarks from `(H, g)` in place (with Marquardt damping `λ` on
their blocks); returns each landmark's inverted block for back-substitution.
"""
function schur_landmarks!(H, g, blocks, λ)
    invs = Vector{SMatrix{3,3,Float64,9}}(undef, length(blocks))
    for (i, b) in enumerate(blocks)
        Hd = b.Hll + λ * Diagonal(diag(b.Hll)) + 1e-9 * I
        Hinv = psd_pinv(SMatrix{3,3,Float64,9}(Hd))
        invs[i] = Hinv
        for (a1, W1) in b.W
            WH = W1 * Hinv
            @views g[_pose_blk(a1)] .-= WH * b.gl
            for (a2, W2) in b.W
                @views H[_pose_blk(a1), _pose_blk(a2)] .-= WH * W2'
            end
        end
    end
    return invs
end

"""
    optimize!(sw) -> sw

Levenberg-Marquardt over the window with landmarks eliminated per step.
"""
function optimize!(sw::SlidingWindowSmoother)
    lms = active_landmarks(sw)
    states = [k.state for k in sw.kfs]
    points = [lm.P for lm in lms]
    cost = total_cost(sw, states, lms, points)
    λ = 1e-4
    D = STATE_DIM * length(states)
    for _ in 1:sw.params.max_iters
        H, g, blocks = build_system(sw, states, lms, points)
        improved = false
        while λ < 1e8
            Hr = copy(H)
            gr = copy(g)
            invs = schur_landmarks!(Hr, gr, blocks, λ)
            sw.H_states = copy(Hr)
            for d in 1:D
                Hr[d, d] += λ * Hr[d, d] + 1e-9
            end
            δx = try
                -(cholesky(Symmetric(Hr)) \ gr)
            catch
                λ *= 10
                continue
            end
            new_states = [retract(states[a], SVector{15}(view(δx, _blk(a)))) for a in eachindex(states)]
            new_points = similar(points)
            for (i, b) in enumerate(blocks)
                rhs = b.gl
                for (a, W) in b.W
                    rhs += W' * SVector{6}(view(δx, _pose_blk(a)))
                end
                new_points[i] = points[i] - invs[i] * rhs
            end
            new_cost = total_cost(sw, new_states, lms, new_points)
            if new_cost < cost
                step = norm(δx)
                states, points = new_states, new_points
                converged = (cost - new_cost) < 1e-6 * cost || step < 1e-8
                cost = new_cost
                λ = max(λ / 3, 1e-7)
                improved = !converged
                break
            end
            λ *= 4
        end
        improved || break
    end
    for (a, kf) in enumerate(sw.kfs)
        x = states[a]   # scrub floating-point drift off SO(3)
        kf.state = NavState(orthonormalize(x.R), x.p, x.v, x.bg, x.ba)
    end
    for (lm, P) in zip(lms, points)
        lm.P = P
    end
    sw.last_cost = cost
    return sw
end

# ---------------------------------------------------------------------------
# Marginalisation

"""
    marginalize_oldest!(sw)

Fold the oldest keyframe into the Gaussian prior. The factors touching it
(old prior, its IMU factor and every observation of the landmarks it sees)
are linearised at the current estimate; those landmarks and the keyframe are
then eliminated with the Schur complement, keeping cost per step `O(1)`.
"""
function marginalize_oldest!(sw::SlidingWindowSmoother)
    old = sw.kfs[1]
    states = [k.state for k in sw.kfs]
    mlms = [lm for lm in active_landmarks(sw) if any(o -> o.kf == old.id, lm.obs)]
    H, g, blocks = build_system(sw, states, mlms, [lm.P for lm in mlms]; imu_pairs=2:2)
    schur_landmarks!(H, g, blocks, 0.0)
    m = 1:STATE_DIM
    r = STATE_DIM+1:size(H, 1)
    Hmm_inv = psd_pinv(Symmetric(H[m, m]))
    Hrm = H[r, m]
    Hn = H[r, r] - Hrm * Hmm_inv * Hrm'
    gn = g[r] - Hrm * Hmm_inv * g[m]
    sw.prior = MargPrior([k.id for k in sw.kfs[2:end]], (Hn + Hn') / 2, gn, states[2:end])

    for lm in mlms
        delete!(sw.landmarks, lm.id)
    end
    for (id, lm) in sw.landmarks
        filter!(o -> o.kf != old.id, lm.obs)
        if isempty(lm.obs)
            delete!(sw.landmarks, id)
        elseif length(lm.obs) < 2
            lm.triangulated = false
        end
    end
    popfirst!(sw.kfs)
    sw.kfs[1].pim = nothing
    return sw
end
