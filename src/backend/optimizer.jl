# Factor linearisation, Schur-complement Levenberg-Marquardt and marginalisation.
#
# All costs are ½ rᵀ Ω r over tangent-space perturbations `x ⊞ δ`. The
# reprojection Jacobian is analytic (it is evaluated for every observation);
# the 15×30 IMU Jacobian comes from ForwardDiff, exact for the residual as
# written, and is only needed once per keyframe pair and iteration.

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
    return imu_residual(xi, xj, pim), ForwardDiff.jacobian(f, zero(SVector{30,Float64}))
end

# ---------------------------------------------------------------------------
# Visual reprojection factor

"Whitened reprojection residual of landmark `P` seen by `cam` from body pose `x`."
@inline function reproj_residual(cam::MonoCam, x::NavState, P::StaticVector{3}, uv, inv_σ)
    return (project(cam, world_to_camera(cam, x.R, x.p, P)) - uv) * inv_σ
end

"""
    reproj_linearize(cam, x, P, uv, inv_σ) -> (r, Jx, Jl, depth)

Whitened residual, its 2×6 Jacobian with respect to the pose perturbation
`[δφ, δp]` (`R Exp(δφ)`, `p + δp`), its 2×3 Jacobian with respect to the
landmark, and the depth of `P` in the camera.
"""
@inline function reproj_linearize(cam::MonoCam, x::NavState{Float64}, P::SVector{3,Float64}, uv, inv_σ)
    R_bc = rotation(cam.T_bc)
    t_bc = translation(cam.T_bc)
    Pb = x.R' * (P - x.p)
    Pc = R_bc' * (Pb - t_bc)
    K = cam.K
    iz = 1 / Pc[3]
    u, v = Pc[1] * iz, Pc[2] * iz
    r = SVector(K[1, 1] * u + K[1, 2] * v + K[1, 3] - uv[1], K[2, 2] * v + K[2, 3] - uv[2]) * inv_σ
    # ∂π/∂Pc (pinhole with skew)
    Jπ = SMatrix{2,3,Float64,6}(K[1, 1] * iz, 0.0, K[1, 2] * iz, K[2, 2] * iz,
                                -(K[1, 1] * u + K[1, 2] * v) * iz, -K[2, 2] * v * iz) * inv_σ
    A = Jπ * R_bc'                       # ∂r/∂Pb
    Jφ = A * skew(Pb)                    # Pb(δφ) ≈ Pb + [Pb]× δφ
    Jp = -A * x.R'
    return r, hcat(Jφ, Jp), -Jp, Pc[3]
end

"Huber cost and IRLS weight of a whitened residual norm `e`."
@inline huber(e, k) = e <= k ? (e^2 / 2, 1.0) : (k * (e - k / 2), k / e)

# ---------------------------------------------------------------------------
# Cost evaluation

function _prior_delta!(δ::Vector{Float64}, sw::SlidingWindowSmoother, states)
    pr = sw.prior::MargPrior
    resize!(δ, length(pr.g))
    for (k, id) in enumerate(pr.ids)
        δ[_blk(k)] .= local_coords(pr.xlin[k], states[kf_index(sw, id)])
    end
    return δ
end

"""
    total_cost(sw, states, lms, points) -> Float64

Robust objective at the given keyframe states and landmark positions
(`points[i]` belongs to `lms[i]`).
"""
function total_cost(sw::SlidingWindowSmoother, states, lms, points)
    c = 0.0
    if sw.prior !== nothing
        pr = sw.prior
        δ = _prior_delta!(sw.ws.δp, sw, states)
        mul!(resize!(sw.ws.Hδ, length(δ)), pr.H, δ)
        c += dot(pr.g, δ) + dot(δ, sw.ws.Hδ) / 2
    end
    for a in 2:length(states)
        r = imu_residual(states[a-1], states[a], sw.kfs[a].pim)
        c += dot(r, sw.kfs[a].Ω * r) / 2
    end
    inv_σ = 1 / sw.params.σ_px
    k = sw.params.huber_px * inv_σ
    mind = sw.params.min_depth
    @inbounds for i in eachindex(lms, points)
        P = points[i]
        for o in lms[i].obs
            x = states[kf_index(sw, o.kf)]
            cam = sw.cams[o.cam]
            Pc = world_to_camera(cam, x.R, x.p, P)
            if Pc[3] <= mind
                c += 10k        # constant penalty: treated as an outlier
            else
                c += huber(norm((project(cam, Pc) - o.uv) * inv_σ), k)[1]
            end
        end
    end
    return c
end

# ---------------------------------------------------------------------------
# Normal equations with landmarks eliminated by the Schur complement

"""
    build_system!(sw, states, lms, points; imu_pairs, include_prior=true)

Assemble the Gauss-Newton system over the keyframe states into `sw.ws.H`,
`sw.ws.g` and the landmark blocks into `sw.ws.blocks` (landmarks not yet
eliminated).
"""
function build_system!(sw::SlidingWindowSmoother, states, lms, points; imu_pairs=2:length(states),
                       include_prior::Bool=true)
    ws = _ensure_size!(sw.ws, STATE_DIM * length(states))
    H, g = ws.H, ws.g
    fill!(H, 0.0)
    fill!(g, 0.0)

    if include_prior && sw.prior !== nothing
        pr = sw.prior
        δ = _prior_delta!(ws.δp, sw, states)
        mul!(resize!(ws.Hδ, length(δ)), pr.H, δ)
        ws.Hδ .+= pr.g
        m = length(pr.ids)
        # d(x ⊟ x_lin)/dδ is the identity except Jr⁻¹ on each rotation block.
        Jφ = [right_jacobian_inv(SVector(δ[_blk(k)[1]], δ[_blk(k)[2]], δ[_blk(k)[3]])) for k in 1:m]
        for k1 in 1:m
            a1 = kf_index(sw, pr.ids[k1])
            b1 = _blk(k1)
            gk = SVector{15}(view(ws.Hδ, b1))
            gk = vcat(Jφ[k1]' * gk[SOneTo(3)], gk[SVector{12}(4:15)])
            @views g[_blk(a1)] .+= gk
            for k2 in 1:m
                a2 = kf_index(sw, pr.ids[k2])
                Hk = SMatrix{15,15}(view(pr.H, b1, _blk(k2)))
                Hk = _rot_left(Jφ[k1]', _rot_right(Hk, Jφ[k2]))
                @views H[_blk(a1), _blk(a2)] .+= Hk
            end
        end
    end

    for a in imu_pairs
        kf = sw.kfs[a]
        r, J = imu_linearize(states[a-1], states[a], kf.pim)
        JtΩ = J' * kf.Ω
        Hf = JtΩ * J
        gf = JtΩ * r
        ia, ib = _blk(a - 1), _blk(a)
        i1, i2 = SOneTo(15), SVector{15}(16:30)
        @views begin
            H[ia, ia] .+= Hf[i1, i1]
            H[ia, ib] .+= Hf[i1, i2]
            H[ib, ia] .+= Hf[i2, i1]
            H[ib, ib] .+= Hf[i2, i2]
            g[ia] .+= gf[i1]
            g[ib] .+= gf[i2]
        end
    end

    inv_σ = 1 / sw.params.σ_px
    k = sw.params.huber_px * inv_σ
    mind = sw.params.min_depth
    B = empty!(ws.blocks)
    @inbounds for i in eachindex(lms, points)
        P = points[i]
        Hll = zero(SMatrix{3,3,Float64,9})
        gl = zero(SVector{3,Float64})
        for o in lms[i].obs
            a = kf_index(sw, o.kf)
            r, Jx, Jl, depth = reproj_linearize(sw.cams[o.cam], states[a], P, o.uv, inv_σ)
            depth <= mind && continue
            w = huber(norm(r), k)[2]
            ip = _pose_blk(a)
            wJx = w * Jx'
            @views H[ip, ip] .+= wJx * Jx
            @views g[ip] .+= wJx * r
            Hll += w * (Jl' * Jl)
            gl += w * (Jl' * r)
            push!(B.kf, a)
            push!(B.W, wJx * Jl)
        end
        push!(B.Hll, Hll)
        push!(B.gl, gl)
        push!(B.first, length(B.kf) + 1)
    end
    return H, g, B
end

# Multiply only the rotation rows / columns of a 15×15 block by a 3×3 matrix.
@inline function _rot_right(H::SMatrix{15,15}, J::SMatrix{3,3})
    M = MMatrix(H)
    M[:, 1:3] .= H[:, SOneTo(3)] * J
    return SMatrix(M)
end
@inline function _rot_left(J::SMatrix{3,3}, H::SMatrix{15,15})
    M = MMatrix(H)
    M[1:3, :] .= J * H[SOneTo(3), :]
    return SMatrix(M)
end

"""
    schur_landmarks!(H, g, B, λ)

Eliminate the landmarks in `B` from `(H, g)` in place, with Marquardt damping
`λ` on their blocks, storing each inverted block in `B.inv`.
"""
function schur_landmarks!(H, g, B::LandmarkBlocks, λ)
    resize!(B.inv, length(B.Hll))
    @inbounds for i in eachindex(B.Hll)
        Hll = B.Hll[i]
        Hinv = psd_pinv(Hll + λ * Diagonal(diag(Hll)) + 1e-9I)
        B.inv[i] = Hinv
        r = B.first[i]:B.first[i+1]-1
        for o1 in r
            WH = B.W[o1] * Hinv
            ip1 = _pose_blk(B.kf[o1])
            @views g[ip1] .-= WH * B.gl[i]
            for o2 in r
                @views H[ip1, _pose_blk(B.kf[o2])] .-= WH * B.W[o2]'
            end
        end
    end
    return B
end

"Back-substituted landmark update for state step `δx`."
function _landmark_step(B::LandmarkBlocks, i::Int, δx)
    rhs = B.gl[i]
    @inbounds for o in B.first[i]:B.first[i+1]-1
        rhs += B.W[o]' * SVector{6}(view(δx, _pose_blk(B.kf[o])))
    end
    return -(B.inv[i] * rhs)
end

"""
    optimize!(sw) -> sw

Levenberg-Marquardt over the window with landmarks eliminated per step.
"""
function optimize!(sw::SlidingWindowSmoother)
    lms = active_landmarks(sw)
    states = [k.state for k in sw.kfs]
    points = [lm.P for lm in lms]
    new_states = similar(states)
    new_points = similar(points)
    cost = total_cost(sw, states, lms, points)
    λ = 1e-4
    D = STATE_DIM * length(states)
    ws = sw.ws
    for _ in 1:sw.params.max_iters
        H, g, B = build_system!(sw, states, lms, points)
        improved = false
        while λ < 1e8
            Hr, gr = ws.Hr, ws.gr
            copyto!(Hr, H)
            copyto!(gr, g)
            schur_landmarks!(Hr, gr, B, λ)
            @inbounds for d in 1:D
                Hr[d, d] += λ * Hr[d, d] + 1e-9
            end
            F = cholesky!(Symmetric(Hr); check=false)
            if !issuccess(F)
                λ *= 10
                continue
            end
            δx = ldiv!(ws.δx, F, gr)
            δx .*= -1
            for a in eachindex(states)
                new_states[a] = retract(states[a], SVector{15}(view(δx, _blk(a))))
            end
            for i in eachindex(points)
                new_points[i] = points[i] + _landmark_step(B, i, δx)
            end
            new_cost = total_cost(sw, new_states, lms, new_points)
            if new_cost < cost
                converged = (cost - new_cost) < 1e-6 * cost || norm(δx) < 1e-8
                states, new_states = new_states, states
                points, new_points = new_points, points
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
    H, g, B = build_system!(sw, states, mlms, [lm.P for lm in mlms]; imu_pairs=2:2)
    schur_landmarks!(H, g, B, 0.0)
    m = 1:STATE_DIM
    r = STATE_DIM+1:size(H, 1)
    Hmm_inv = psd_pinv(Symmetric(H[m, m]))
    Hrm = H[r, m]
    K = Hrm * Hmm_inv
    Hn = H[r, r] - K * Hrm'
    gn = g[r] - K * g[m]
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
