using VisualInertialOdometry, VisualInertialOdometry.Simulation
using StaticArrays, LinearAlgebra, Random, Test
import Aqua
import ForwardDiff

"Feed a dataset (or a slice of it) through an estimator, IMU first."
function run_estimator!(est, imu, frames)
    k = 1
    for f in frames
        while k <= length(imu) && imu[k].t <= f.t
            add_imu!(est, imu[k])
            k += 1
        end
        add_frame!(est, f)
    end
    return est
end

roterr(A, B) = rad2deg(norm(so3_log(A' * B)))

@testset "VisualInertialOdometry" begin

@testset "SO(3)" begin
    rng = Xoshiro(1)
    for _ in 1:100
        ω = randn(rng, SVector{3}) * rand(rng) * 3
        R = so3_exp(ω)
        @test R' * R ≈ I atol = 1e-12
        @test det(R) ≈ 1
        @test so3_exp(so3_log(R)) ≈ R atol = 1e-9
        δ = 1e-6 * randn(rng, SVector{3})
        @test so3_exp(ω + δ) ≈ R * so3_exp(right_jacobian(ω) * δ) atol = 1e-11
        @test right_jacobian(ω) * right_jacobian_inv(ω) ≈ I atol = 1e-9
    end
    @test so3_log(so3_exp(SVector(0.0, 0.0, π - 1e-7))) ≈ SVector(0.0, 0.0, π - 1e-7) atol = 1e-6
    @test norm(so3_log(SMatrix{3,3}(1.0I))) == 0
    # Differentiable at the identity (no NaNs from sqrt(0) / acos(1))
    J = ForwardDiff.jacobian(δ -> so3_log(so3_exp(δ)), zero(SVector{3}))
    @test J ≈ I
    R = so3_exp(SVector(0.1, 0.2, 0.3))
    Rn = orthonormalize(R + 1e-4 * randn(rng, SMatrix{3,3}))
    @test Rn' * Rn ≈ I atol = 1e-12
end

@testset "NavState retraction" begin
    x = NavState(so3_exp(SVector(0.3, -0.2, 1.0)), SVector(1.0, 2, 3), SVector(0.1, 0, 0),
                 SVector(0.01, 0, 0), SVector(0, 0.1, 0))
    δ = SVector{15}(0.01 * (1:15))
    @test local_coords(x, retract(x, δ)) ≈ δ atol = 1e-12
end

@testset "SPSC ring buffer" begin
    r = SPSCRing{Int}(5)
    @test VisualInertialOdometry.capacity(r) == 8
    @test all(trypush!(r, i) for i in 1:8)
    @test !trypush!(r, 9)
    @test VisualInertialOdometry.dropped(r) == 1
    @test [trypop!(r) for _ in 1:8] == 1:8
    @test trypop!(r) === nothing
    # Concurrent producer / consumer keep order and lose nothing.
    r = SPSCRing{Int}(64)
    N = 100_000
    prod = Threads.@spawn for i in 1:N
        while !trypush!(r, i)
            yield()
        end
    end
    got = Int[]
    while length(got) < N
        x = trypop!(r)
        x === nothing ? yield() : push!(got, x)
    end
    wait(prod)
    @test got == 1:N
end

@testset "IMU denoising" begin
    h = StreamingHampel{9}(; k=4.0, min_dev=0.1)
    rng = Xoshiro(2)
    xs = [SVector(1.0, 2.0, 3.0) + 0.01 * randn(rng, SVector{3}) for _ in 1:2000]
    xs[100] = SVector(1.0, 50.0, 3.0)
    xs[1500] = SVector(-20.0, 2.0, 3.0)
    ys = [filter!(h, x) for x in xs]
    @test abs(ys[100][2] - 2.0) < 0.05
    @test abs(ys[1500][1] - 1.0) < 0.05
    @test h.rejected == 2                       # clean samples pass untouched
    @test all(ys[k] == xs[k] for k in eachindex(xs) if k ∉ (100, 1500))
    # Butterworth: unit DC gain, strong attenuation well above cutoff.
    f = Biquad3(20.0, 400.0)
    y = SVector(0.0, 0.0, 0.0)
    for k in 1:400
        y = filter!(f, SVector(1.0, sin(2π * 150 * k / 400), 0.0))
    end
    @test y[1] ≈ 1 atol = 1e-6
    @test abs(y[2]) < 0.05
    d = ImuDenoiser()
    @test denoise!(d, ImuSample(1.0, SVector(0.0, 0, 0), SVector(0, 0, 9.81))) !== nothing
    @test denoise!(d, ImuSample(0.5, SVector(0.0, 0, 0), SVector(0, 0, 9.81))) === nothing
    @test denoise!(d, ImuSample(2.0, SVector(NaN, 0, 0), SVector(0, 0, 9.81))) === nothing
    @test d.invalid == 2
end

@testset "IMU preintegration" begin
    traj = figure_eight()
    noise = ImuNoise()
    imu = simulate_imu(traj, 0.0, 1.0; rate=1000, noise=ImuNoise(σ_g=0, σ_a=0, σ_bg=0, σ_ba=0))
    xi = true_state(traj, 0.0)
    pim = PreintegratedIMU(xi)
    for k in 1:length(imu)-1
        a, b = imu[k], imu[k+1]
        pim = integrate(pim, (a.gyro + b.gyro) / 2, (a.accel + b.accel) / 2, b.t - a.t, noise)
    end
    xj = true_state(traj, 1.0)
    xp = predict(xi, pim)
    @test norm(xp.p - xj.p) < 2e-3
    @test norm(xp.v - xj.v) < 2e-3
    @test roterr(xp.R, xj.R) < 0.01
    @test norm(imu_residual(xi, xj, pim)) < 5e-3
    @test check_invariants(pim).ok
    @test isposdef(Symmetric(Matrix(imu_information(pim, noise))))

    # First-order bias correction ≈ re-integration with the new bias.
    δbg = SVector(0.002, -0.001, 0.003)
    δba = SVector(0.02, 0.01, -0.03)
    pim2 = PreintegratedIMU(xi.bg + δbg, xi.ba + δba)
    for k in 1:length(imu)-1
        a, b = imu[k], imu[k+1]
        pim2 = integrate(pim2, (a.gyro + b.gyro) / 2, (a.accel + b.accel) / 2, b.t - a.t, noise)
    end
    ΔR, Δv, Δp = VisualInertialOdometry.bias_corrected(pim, xi.bg + δbg, xi.ba + δba)
    @test roterr(ΔR, pim2.ΔR) < 1e-3
    @test norm(Δv - pim2.Δv) < 1e-4
    @test norm(Δp - pim2.Δp) < 1e-4

    # The inner loop is allocation-free. Measured inside a function: at testset
    # scope Julia ≤ 1.11 boxes the variables and reports spurious allocations.
    ω, a = SVector(0.1, 0.2, 0.3), SVector(0.0, 0.0, 9.81)
    allocs(p, ω, a, n) = @allocated integrate(p, ω, a, 0.005, n)
    allocs(pim, ω, a, noise)
    @test allocs(pim, ω, a, noise) == 0
end

@testset "Front-end primitives" begin
    cam = forward_camera()
    lms = cylinder_landmarks(1500; rng=Xoshiro(3))
    traj = figure_eight()
    x1 = true_state(traj, 1.0)
    img1 = render_image(cam, x1, lms)
    pyr1 = ImagePyramid(img1, 3)
    corners = shi_tomasi(pyr1, 100; min_dist=15)
    @test length(corners) >= 50
    @test all(minimum(norm(c - d) for d in corners if d !== c) >= 15 - 1e-9 for c in corners)

    # KLT recovers a known sub-pixel translation.
    shift = SVector(3.4, -2.7)
    h, w = size(img1)
    img2 = [VisualInertialOdometry.bilinear(img1, Float32(u - shift[1]), Float32(v - shift[2])) for v in 0:h-1, u in 0:w-1]
    pyr2 = ImagePyramid(img2, 3)
    errs = Float64[]
    for c in corners
        VisualInertialOdometry.in_image(size(pyr1), c, 30) || continue
        q, ok = klt_track(pyr1, pyr2, c)
        ok && push!(errs, norm(q - (c + shift)))
    end
    @test length(errs) >= 30
    @test sum(errs) / length(errs) < 0.1

    # Triangulation from exact rays.
    P = SVector(1.0, 2.0, 8.0)
    views = [(so3_exp(SVector(0.0, 0.1k, 0.0)), SVector(0.3k, 0.0, 0.0), nothing) for k in 0:2]
    views = [(R, c, (Pc = R' * (P - c); Pc / Pc[3])) for (R, c, _) in views]
    X, ok = triangulate(views)
    @test ok
    @test X ≈ P atol = 1e-8

    # RANSAC rejects gross outliers.
    rng = Xoshiro(4)
    R = so3_exp(SVector(0.02, -0.05, 0.01)); t = SVector(0.3, 0.05, 0.02)
    pts = [SVector(4randn(rng), 3randn(rng), 6 + 4rand(rng)) for _ in 1:100]
    x1n = [SVector(p[1] / p[3], p[2] / p[3]) for p in pts]
    x2n = map(pts) do p
        q = R * p + t
        SVector(q[1] / q[3], q[2] / q[3])
    end
    bad = 1:10
    for k in bad
        x2n[k] += SVector(0.05, -0.04)
    end
    inl = ransac_essential(x1n, x2n; thresh=1 / 400, rng)
    @test !any(inl[bad])
    @test count(inl) >= 85
end

@testset "VIO back-end, monocular features" begin
    d = make_dataset(duration=10.0, seed=1)
    est = VIOEstimator(d.rig; initial_state=d(0.0))
    run_estimator!(est, d.imu, d.frames)
    T = d.frames[end].t
    x = current_state(est)
    # Dead reckoning drifts by metres over 10 s; VIO must stay within decimetres.
    @test norm(x.p - d(T).p) < 0.3
    @test roterr(x.R, d(T).R) < 2.0
    @test norm(x.v - d(T).v) < 0.3
    errs = [norm(s.p - d(t).p) for (t, s) in trajectory(est)]
    @test sqrt(sum(abs2, errs) / length(errs)) < 0.3
    @test window_length(est.backend) == est.backend.params.window_size
    @test est.health.ok
    Σ = state_covariance(est)
    @test check_invariants(x; Σ).ok
    @test all(check_invariants(s).ok for s in keyframe_states(est))
    # High-rate propagation between frames is consistent with the last estimate.
    @test norm(propagate(est, T).p - x.p) < 1e-6
end

@testset "IMU spike robustness" begin
    d = make_dataset(duration=5.0, seed=3, spikes=0.02)
    T = d.frames[end].t
    clean = run_estimator!(VIOEstimator(d.rig; initial_state=d(0.0)), d.imu, d.frames)
    raw = run_estimator!(VIOEstimator(d.rig; initial_state=d(0.0), denoiser=nothing), d.imu, d.frames)
    e_clean = norm(current_state(clean).p - d(T).p)
    e_raw = norm(current_state(raw).p - d(T).p)
    @test clean.denoiser.accel_hampel.rejected > 0
    @test e_clean < 0.3
    @test e_clean < e_raw
end

@testset "VIO back-end, stereo features" begin
    rig = StereoCam(forward_camera(), 0.12)
    d = make_dataset(; rig, duration=6.0, seed=5)
    @test any(o.cam == 2 for o in d.frames[1].obs)
    est = VIOEstimator(rig; initial_state=d(0.0))
    run_estimator!(est, d.imu, d.frames)
    T = d.frames[end].t
    @test norm(current_state(est).p - d(T).p) < 0.3
end

@testset "Gravity-aligned initialisation" begin
    R0 = so3_exp(SVector(0.2, -0.15, 0.0))
    imu = [ImuSample(0.005k, SVector(0.001, -0.002, 0.0005), R0' * SVector(0.0, 0.0, 9.81)) for k in 0:200]
    est = VIOEstimator(forward_camera(); denoiser=nothing)
    foreach(s -> add_imu!(est, s), imu)
    add_frame!(est, FeatureFrame(1.0, FeatureObs[]))
    x = current_state(est)
    @test x.R * SVector(0, 0, 1.0) ≈ R0 * SVector(0, 0, 1.0) atol = 1e-9  # same gravity direction
    @test x.bg ≈ SVector(0.001, -0.002, 0.0005)
end

@testset "Image front-end + estimator (monocular)" begin
    cam = forward_camera()
    d = make_dataset(; rig=cam, duration=4.0, seed=7)
    fe = FrontEnd(cam)
    est = VIOEstimator(cam; initial_state=d(0.0))
    k = 1
    ntracked = Int[]
    for f in d.frames
        img = render_image(cam, d(f.t), d.landmarks)
        ff = process_frame!(fe, f.t, img)
        push!(ntracked, length(ff.obs))
        while k <= length(d.imu) && d.imu[k].t <= f.t
            add_imu!(est, d.imu[k])
            k += 1
        end
        add_frame!(est, ff)
    end
    @test minimum(ntracked) >= 50
    T = d.frames[end].t
    @test norm(current_state(est).p - d(T).p) < 0.3
end

@testset "Stereo and thermal front-ends" begin
    rig = StereoCam(forward_camera(), 0.12)
    traj = figure_eight()
    lms = cylinder_landmarks(1500; rng=Xoshiro(8))
    x = true_state(traj, 2.0)
    fe = FrontEnd(rig)
    ff = process_frame!(fe, 2.0, render_image(rig.left, x, lms), render_image(rig.right, x, lms))
    left = Dict(o.id => o.uv for o in ff.obs if o.cam == 1)
    right = [o for o in ff.obs if o.cam == 2]
    @test length(right) >= 0.5 * length(left)
    # Right matches are consistent with a horizontal rectified baseline.
    @test all(abs(o.uv[2] - left[o.id][2]) < 2.0 for o in right)

    rgb = forward_camera()
    th = ThermalRGBCam(rgb, rgb.K, make_pose(SMatrix{3,3}(1.0I), SVector(0.0, 0.05, 0.0)))
    fe = FrontEnd(th)
    img = render_image(rgb, x, lms)
    ff = process_frame!(fe, 0.0, img, 1 .- img)             # inverted radiometry
    @test any(o.cam == 1 for o in ff.obs) && any(o.cam == 2 for o in ff.obs)
    ff = process_frame!(fe, 0.05, fill(0.01f0, size(img)), 1 .- img)  # RGB goes dark
    @test !any(o.cam == 1 for o in ff.obs)
    @test count(o -> o.cam == 2, ff.obs) >= 50
end

@testset "Threaded pipeline" begin
    d = make_dataset(duration=3.0, seed=9)
    states = Tuple{Float64,NavState{Float64}}[]
    pipe = VIOPipeline(d.rig; initial_state=d(0.0), on_state=(t, x, h) -> push!(states, (t, x)))
    start!(pipe)
    producer = Threads.@spawn for s in d.imu
        while !push_imu!(pipe, s)
            yield()
        end
    end
    for f in d.frames
        push_features!(pipe, f)
    end
    wait(producer)
    stop!(pipe)
    @test length(states) == length(d.frames)
    T = d.frames[end].t
    @test norm(current_state(pipe).p - d(T).p) < 0.3
end

@testset "Invariants" begin
    x = NavState()
    @test check_invariants(x).ok
    bad = NavState(SMatrix{3,3}(1.1I), x.p, SVector(100.0, 0, 0), x.bg, x.ba)
    r = check_invariants(bad)
    @test !r.ok && length(r.violations) >= 2
    @test_throws InvariantViolation assert_invariants(bad)
    @test !check_invariants(x; Σ=-Matrix(1.0I, 15, 15)).ok
end


@testset "Analytic reprojection Jacobian" begin
    cam = forward_camera()
    rng = Xoshiro(11)
    for _ in 1:20
        x = NavState(so3_exp(0.3randn(rng, SVector{3})), randn(rng, SVector{3}), zero(SVector{3}),
                     zero(SVector{3}), zero(SVector{3}))
        R_wc, c = VisualInertialOdometry.camera_pose(cam, x)
        P = c + R_wc * SVector(randn(rng), randn(rng), 5 + rand(rng))
        uv = SVector(300.0, 200.0)
        r, Jx, Jl, depth = VisualInertialOdometry.reproj_linearize(cam, x, P, uv, 0.7)
        function f(z)
            o = zero(z[SVector(1, 2, 3)])
            xz = NavState(x.R * so3_exp(z[SVector(1, 2, 3)]), x.p + z[SVector(4, 5, 6)], o, o, o)
            return VisualInertialOdometry.reproj_residual(cam, xz, P + z[SVector(7, 8, 9)], uv, 0.7)
        end
        J = ForwardDiff.jacobian(f, zero(SVector{9}))
        @test r ≈ f(zero(SVector{9}))
        @test hcat(Jx, Jl) ≈ J rtol = 1e-9
        @test depth > 0
    end
end

@testset "Lens distortion" begin
    cam = forward_camera(dist=(-0.28, 0.07, 2e-4, 1.8e-5))   # EuRoC-like radtan
    @test has_distortion(cam)
    @test !has_distortion(forward_camera())
    xn = SVector(0.31, -0.22)
    @test VisualInertialOdometry.distort_jacobian(cam, xn) ≈ ForwardDiff.jacobian(z -> VisualInertialOdometry.distort(cam, z), xn)
    for uv in (SVector(10.0, 15.0), SVector(320.0, 240.0), SVector(600.0, 400.0))
        und = undistort_point(cam, uv)
        xn = VisualInertialOdometry.unproject(cam, und)
        @test VisualInertialOdometry.distorted_pixel(cam, SVector(xn[1], xn[2])) ≈ uv atol = 1e-6
    end
    # Front-end on a distorted image emits undistorted (pinhole) pixels.
    lms = cylinder_landmarks(1500; rng=Xoshiro(12))
    x = true_state(figure_eight(), 1.0)
    ff = process_frame!(FrontEnd(cam), 1.0, render_image(cam, x, lms))
    pin = [project(cam, Pc) for Pc in (world_to_camera(cam, x.R, x.p, P) for P in lms) if Pc[3] > 0.3]
    near = [minimum(norm(o.uv - q) for q in pin) for o in ff.obs]
    @test length(ff.obs) >= 50
    @test count(<(1.5), near) >= 0.9 * length(near)
end

@testset "Gyro-aided tracking" begin
    cam = forward_camera()
    lms = cylinder_landmarks(2500; rng=Xoshiro(13))
    x0 = true_state(figure_eight(), 1.0)
    ΔR = so3_exp(SVector(0.0, 0.0, deg2rad(12)))            # 12° yaw between frames (~85 px)
    x1 = NavState(x0.R * ΔR, x0.p, x0.v, x0.bg, x0.ba)
    img0, img1 = render_image(cam, x0, lms), render_image(cam, x1, lms)
    function tracked(hint)
        fe = FrontEnd(cam; params=FrontEndParams(redetect_fraction=1.0))
        f0 = process_frame!(fe, 0.0, img0)
        f1 = process_frame!(fe, 0.05, img1; rotation_hint=hint)
        return length(intersect(Set(o.id for o in f0.obs), Set(o.id for o in f1.obs)))
    end
    with, without = tracked(ΔR), tracked(nothing)
    @test with >= 100
    @test with > 2without
    @test all(tracked(ΔR) == with for _ in 1:3)   # deterministic across threads
    # gyro_rotation integrates the rate back to the rotation.
    imu = [ImuSample(0.001k, SVector(0.0, 0.0, deg2rad(12) / 0.05), SVector(0, 0, 9.81)) for k in 0:60]
    @test gyro_rotation(imu, 0.0, 0.05) ≈ ΔR atol = 1e-9
end

@testset "Trajectory metrics" begin
    d = make_dataset(duration=4.0, seed=14)
    gt = [(t, d(t)) for t in 0:0.05:4]
    Rz = VisualInertialOdometry.rotz(0.7)
    shifted = [(t, NavState(Rz * x.R, Rz * x.p + SVector(1.0, -2.0, 0.5), x.v, x.bg, x.ba)) for (t, x) in gt]
    @test absolute_trajectory_error(shifted, gt).rmse < 1e-9          # yaw + translation removed
    @test absolute_trajectory_error(shifted, d; align=:none).rmse > 1
    et, er = relative_pose_error(shifted, d; delta=1.0)
    @test et.max < 1e-9
    @test er.max < 1e-6
    noisy = [(t, NavState(x.R, x.p + SVector(0.1, 0, 0), x.v, x.bg, x.ba)) for (t, x) in gt]
    @test absolute_trajectory_error(noisy, gt; align=:none).rmse ≈ 0.1
    @test ground_truth_at(gt, 1.025).p ≈ d(1.025).p atol = 1e-3
end

@testset "Dataset IO" begin
    dir = mktempdir()
    for _ in 1:10
        R = so3_exp(randn(SVector{3}))
        @test quat_to_rot(rot_to_quat(R)...) ≈ R atol = 1e-12
    end
    traj = [(t, true_state(figure_eight(), t)) for t in 0:0.5:3]
    back = read_tum(write_tum(joinpath(dir, "traj.txt"), traj))
    @test all(a[1] ≈ b[1] && a[2].p ≈ b[2].p && a[2].R ≈ b[2].R for (a, b) in zip(traj, back))

    open(joinpath(dir, "imu.csv"), "w") do io
        println(io, "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y,w_RS_S_z,a_RS_S_x [m s^-2],a_RS_S_y,a_RS_S_z")
        println(io, "1403636579758555392,-0.099,0.142,0.022,8.11,0.08,-2.68")
        println(io, "1403636579763555584,-0.098,0.146,0.020,8.13,0.07,-2.64")
    end
    imu = read_euroc_imu(joinpath(dir, "imu.csv"))
    @test length(imu) == 2
    @test imu[2].t - imu[1].t ≈ 0.005 atol = 1e-6
    @test imu[1].accel ≈ SVector(8.11, 0.08, -2.68)

    open(joinpath(dir, "gt.csv"), "w") do io
        println(io, "#timestamp, p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z [], v_RS_R_x [m s^-1], v_RS_R_y [m s^-1], v_RS_R_z [m s^-1], b_w_RS_S_x [rad s^-1], b_w_RS_S_y [rad s^-1], b_w_RS_S_z [rad s^-1], b_a_RS_S_x [m s^-2], b_a_RS_S_y [m s^-2], b_a_RS_S_z [m s^-2]")
        println(io, "1403636580838555648,4.688,-1.786,0.783,0.534,-0.153,-0.827,-0.082,-0.027,0.033,-0.800,-0.003,0.021,0.078,-0.025,0.136,0.075")
    end
    g = read_euroc_groundtruth(joinpath(dir, "gt.csv"))
    @test g[1][2].p ≈ SVector(4.688, -1.786, 0.783)
    @test g[1][2].ba ≈ SVector(-0.025, 0.136, 0.075)
    @test check_invariants(g[1][2]).ok

    open(joinpath(dir, "sensor.yaml"), "w") do io
        print(io, """
        sensor_type: camera
        T_BS:
          cols: 4
          rows: 4
          data: [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975,
                 0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768,
                -0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949,
                 0.0, 0.0, 0.0, 1.0]
        rate_hz: 20
        resolution: [752, 480]
        camera_model: pinhole
        intrinsics: [458.654, 457.296, 367.215, 248.375] #fu, fv, cu, cv
        distortion_model: radial-tangential
        distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
        """)
    end
    cam = read_euroc_camera_model(joinpath(dir, "sensor.yaml"))
    @test cam.K[1, 1] ≈ 458.654 && cam.K[2, 3] ≈ 248.375
    @test cam.D ≈ SVector(-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05)
    @test cam.T_bc[1, 4] ≈ -0.0216401454975 && cam.T_bc[2, 1] ≈ 0.999557249008
    @test norm(VisualInertialOdometry.rotation(cam.T_bc)' * VisualInertialOdometry.rotation(cam.T_bc) - I) < 1e-6

    mkpath(joinpath(dir, "cam0", "data"))
    open(joinpath(dir, "cam0", "data.csv"), "w") do io
        println(io, "#timestamp [ns],filename")
        println(io, "1403636579763555584,1403636579763555584.png")
    end
    ts, files = read_euroc_camera(joinpath(dir, "cam0"))
    @test ts[1] ≈ 1403636579.763555584 && endswith(files[1], joinpath("cam0", "data", "1403636579763555584.png"))
end

@testset "Bounded trajectory" begin
    d = make_dataset(duration=2.0, seed=15)
    est = run_estimator!(VIOEstimator(d.rig; initial_state=d(0.0), trajectory_capacity=10), d.imu, d.frames)
    @test length(trajectory(est)) == 10
    @test trajectory(est)[end][1] == d.frames[end].t
end

@testset "Threaded pipeline with images" begin
    cam = forward_camera()
    d = make_dataset(; rig=cam, duration=2.0, seed=16)
    pipe = VIOPipeline(cam; initial_state=d(0.0))
    start!(pipe)
    k = 1
    for f in d.frames
        while k <= length(d.imu) && d.imu[k].t <= f.t
            push_imu!(pipe, d.imu[k])
            k += 1
        end
        push_frame!(pipe, f.t, render_image(cam, d(f.t), d.landmarks))
    end
    foreach(s -> push_imu!(pipe, s), d.imu[k:end])
    stop!(pipe)
    @test length(trajectory(pipe)) == length(d.frames)
    @test norm(current_state(pipe).p - d(d.frames[end].t).p) < 0.3
end

@testset "Aqua" begin
    Aqua.test_all(VisualInertialOdometry; ambiguities=false)
    Aqua.test_ambiguities(VisualInertialOdometry)
end

end
