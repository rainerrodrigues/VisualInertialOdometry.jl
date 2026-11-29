# Run VisualInertialOdometry on a synthetic UAV flight and compare it with IMU dead reckoning.
#
#   julia --project=. -t 4 examples/simulated_flight.jl
#
# Add `using SpatialRender` (in an environment that has it) and call
# `visualize(est; ground_truth=gt)` at the end to inspect the result in 3D.

using VisualInertialOdometry, VisualInertialOdometry.Simulation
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
ate = absolute_trajectory_error(trajectory(est), d; align=:none)
rpe_t, rpe_r = relative_pose_error(trajectory(est), d; delta=1.0)
@printf "frames: %d   time: %.2f s (%.2f ms/frame)\n" length(d.frames) elapsed 1000elapsed / length(d.frames)
@printf "VIO  ATE RMSE: %.3f m   final error: %.3f m\n" ate.rmse ate.errors[end]
@printf "VIO  RPE over 1 s: %.3f m, %.3f°\n" rpe_t.rmse rpe_r.rmse
@printf "IMU-only final position error: %.3f m\n" norm(dr.p - d(T).p)
println("health: ", est.health)
gt = [d(t).p for (t, _) in trajectory(est)]
