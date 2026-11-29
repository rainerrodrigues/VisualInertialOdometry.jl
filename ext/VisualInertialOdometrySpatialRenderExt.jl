# 3D telemetry: trajectories, camera frustums and landmarks in SpatialRender.
module VisualInertialOdometrySpatialRenderExt

using VisualInertialOdometry: VisualInertialOdometry, VIOEstimator, VIOPipeline, NavState, cameras, camera_pose, unproject,
                 trajectory, keyframe_states, landmark_positions
using StaticArrays: SVector
import SpatialRender
const SR = SpatialRender

_v3f(p) = SR.Vec3f(Float32(p[1]), Float32(p[2]), Float32(p[3]))

"Wire-frame camera frustum (5 polylines) for every camera of the rig at state `x`."
function _frustums(est::VIOEstimator, x::NavState; size=0.25, color=SR.Vec4f(1, 0.6, 0.1, 1))
    lines = SR.Polyline[]
    for cam in cameras(est.backend.rig)
        R, c = camera_pose(cam, x)
        w, h = 2 * cam.K[1, 3], 2 * cam.K[2, 3]
        corners = [c + size * (R * unproject(cam, SVector(u, v))) for (u, v) in ((0, 0), (w, 0), (w, h), (0, h))]
        push!(lines, SR.Polyline(_v3f.([corners; corners[1:1]]), color))
        for q in corners
            push!(lines, SR.Polyline([_v3f(c), _v3f(q)], color))
        end
    end
    return lines
end

"""
    render_scene(est; ground_truth=nothing, frustum_size=0.25) -> SpatialRender.Scene

Scene with the estimated trajectory (green), optional ground-truth positions
(white; a vector of points), keyframe frustums (orange) and the window's
triangulated landmarks (point cloud coloured by height).
"""
function VisualInertialOdometry.render_scene(est::VIOEstimator; ground_truth=nothing, frustum_size::Real=0.25)
    scene = SR.Scene()
    traj = [_v3f(x.p) for (_, x) in trajectory(est)]
    lines = SR.Polyline[]
    length(traj) >= 2 && push!(lines, SR.Polyline(traj, SR.Vec4f(0.2, 1, 0.3, 1)))
    if ground_truth !== nothing && length(ground_truth) >= 2
        push!(lines, SR.Polyline(_v3f.(ground_truth), SR.Vec4f(1, 1, 1, 0.8)))
    end
    for x in keyframe_states(est)
        append!(lines, _frustums(est, x; size=frustum_size))
    end
    isempty(lines) || SR.add!(scene, SR.LineLayer(lines; name="trajectory", width=2.0))
    lms = landmark_positions(est)
    isempty(lms) || SR.add!(scene, SR.PointCloud(_v3f.(lms); name="landmarks", point_size=4.0))
    return scene
end
VisualInertialOdometry.render_scene(p::VIOPipeline; kwargs...) =
    lock(() -> VisualInertialOdometry.render_scene(p.estimator; kwargs...), p.lock)

"""
    visualize(est; ground_truth=nothing, kwargs...) -> SpatialRender.Viewer

Open a SpatialRender window on [`render_scene`](@ref); extra keywords go to
`SpatialRender.open_viewer` (e.g. `block=false` to keep running).
"""
function VisualInertialOdometry.visualize(est::Union{VIOEstimator,VIOPipeline}; ground_truth=nothing,
                             frustum_size::Real=0.25, kwargs...)
    scene = VisualInertialOdometry.render_scene(est; ground_truth, frustum_size)
    return SR.open_viewer(scene; title="VisualInertialOdometry", kwargs...)
end

end
