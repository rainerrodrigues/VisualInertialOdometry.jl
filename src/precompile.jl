# Compile the common paths at precompile time, so the first estimate does not
# wait tens of seconds for compilation.
@setup_workload begin
    @compile_workload begin
        d = Simulation.make_dataset(duration=0.6, n_landmarks=400, imu_rate=200, cam_rate=20)
        est = VIOEstimator(d.rig; initial_state=d(0.0), params=BackEndParams(window_size=4, kf_max_dt=0.1))
        k = 1
        for f in d.frames
            while k <= length(d.imu) && d.imu[k].t <= f.t
                add_imu!(est, d.imu[k])
                k += 1
            end
            add_frame!(est, f)
        end
        propagate(est, d.frames[end].t)
        check_invariants(current_state(est); Σ=state_covariance(est))
        absolute_trajectory_error(trajectory(est), d)
        fe = FrontEnd(d.rig)
        for t in (0.0, 0.05)
            process_frame!(fe, t, Simulation.render_image(d.rig, d(t), d.landmarks; width=160, height=120);
                           rotation_hint=SMatrix{3,3,Float64,9}(I))
        end
    end
end
