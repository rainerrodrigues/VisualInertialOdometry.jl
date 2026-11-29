# Run JulianVIO on a synthetic UAV flight and compare it with IMU dead reckoning.
#
#   julia --project=. -t 4 examples/simulated_flight.jl
#
# Add `using SpatialRender` (in an environment that has it) and call
# `visualize(est; ground_truth=gt)` at the end to inspect the result in 3D.

using JulianVIO, JulianVIO.Simulation
using LinearAlgebra, Printf

d = make_dataset(duration=20.0, imu_rate=200, cam_rate=20, seed=1)
est = VIOEstimator(d.rig; initial_state=d(0.0))

k = 1
elapsed = @elapsed for f in d.frames
    global k
    while k <= length(d.imu) && d.imu[k].t <= f.t
        add_imu!(est, d.imu[k])
        k += 1
    end
    add_frame!(est, f)
end

dr = d(0.0)   # dead reckoning with the same IMU data
for i in 1:length(d.imu)-1
    global dr
    a, b = d.imu[i], d.imu[i+1]
    pim = integrate(PreintegratedIMU(dr), (a.gyro + b.gyro) / 2, (a.accel + b.accel) / 2, b.t - a.t, ImuNoise())
    dr = predict(dr, pim)
end

T = d.frames[end].t
errs = [norm(x.p - d(t).p) for (t, x) in trajectory(est)]
@printf "frames: %d   time: %.2f s (incl. compilation)\n" length(d.frames) elapsed
@printf "VIO  final position error: %.3f m   RMSE: %.3f m\n" errs[end] sqrt(sum(abs2, errs) / length(errs))
@printf "IMU-only final position error: %.3f m\n" norm(dr.p - d(T).p)
println("health: ", est.health)
gt = [d(t).p for (t, _) in trajectory(est)]
