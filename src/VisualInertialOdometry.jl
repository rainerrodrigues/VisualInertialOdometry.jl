"""
    VisualInertialOdometry

Native Julia visual-inertial odometry: a tightly-coupled fixed-lag smoother
(sliding-window factor graph) on `SO(3) × ℝ¹²`, with on-manifold IMU
preintegration and a multiple-dispatch visual front-end for monocular,
stereo and thermal/RGB camera rigs.

Pipeline: [`ImuDenoiser`](@ref) → [`PreintegratedIMU`](@ref) →
[`FrontEnd`](@ref)/[`process_frame!`](@ref) → [`SlidingWindowSmoother`](@ref),
wrapped by [`VIOEstimator`](@ref) (synchronous) and [`VIOPipeline`](@ref)
(threaded, real-time).
"""
module VisualInertialOdometry

using StaticArrays, LinearAlgebra, Random
import ForwardDiff
using PrecompileTools: @setup_workload, @compile_workload

include("lie.jl")
include("types.jl")
include("camera.jl")
include("buffers.jl")
include("denoise.jl")
include("preintegration.jl")
include("frontend/features.jl")
include("frontend/geometry.jl")
include("frontend/tracker.jl")
include("backend/window.jl")
include("backend/optimizer.jl")
include("invariants.jl")
include("pipeline.jl")
include("evaluate.jl")
include("io.jl")

# Lie groups
export skew, vee, so3_exp, so3_log, right_jacobian, right_jacobian_inv, orthonormalize, rpy
# Types
export AbstractCameraRig, MonoCam, StereoCam, ThermalRGBCam, cameras, NavState, retract,
       local_coords, pose_matrix, make_pose, ImuSample, ImuNoise, GRAVITY
export world_to_camera, project, unproject, camera_pose, distort, undistort_point, has_distortion
# Ingestion
export SPSCRing, trypush!, trypop!, StreamingHampel, Biquad3, ImuDenoiser, denoise!
# Preintegration
export PreintegratedIMU, integrate, bias_corrected, predict, imu_residual, imu_information
# Front-end
export ImagePyramid, build_pyramid!, shi_tomasi, CornerWorkspace, klt_track, KLTParams, KLTBuffer,
       triangulate, ransac_essential, FeatureObs, FeatureFrame, FrontEndParams, FrontEnd,
       process_frame!, gyro_rotation
# Back-end
export BackEndParams, SlidingWindowSmoother, add_keyframe!, optimize!, marginalize_oldest!,
       keyframe_states, landmark_positions, state_covariance, window_length
# Invariants
export InvariantLimits, InvariantReport, InvariantViolation, check_invariants, assert_invariants
# Estimator & pipeline
export VIOEstimator, add_imu!, add_frame!, propagate, trajectory, current_state,
       VIOPipeline, push_imu!, push_frame!, push_features!, start!, stop!
# Evaluation & datasets
export TrajectoryErrors, align_trajectory, absolute_trajectory_error, relative_pose_error,
       ground_truth_at, read_euroc_imu, read_euroc_groundtruth, read_euroc_camera,
       read_euroc_camera_model, write_tum, read_tum, quat_to_rot, rot_to_quat
# Extensions
export clean_imu_log, visualize, render_scene

"""
    clean_imu_log(path; kwargs...) -> Vector{ImuSample}

Clean a recorded IMU log (CSV) offline with KaosCleaner and return samples.
Requires `using KaosCleaner`; see the extension's docstring for options.
"""
function clean_imu_log end

"""
    render_scene(est; kwargs...) -> SpatialRender.Scene

Build a SpatialRender scene with the estimated trajectory, keyframe frustums
and landmarks. Requires `using SpatialRender`.
"""
function render_scene end

"""
    visualize(est; kwargs...)

Open a SpatialRender viewer on [`render_scene`](@ref)`(est)`.
Requires `using SpatialRender`.
"""
function visualize end

include("sim.jl")
include("precompile.jl")

end # module VisualInertialOdometry
