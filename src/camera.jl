# Pinhole projection between world points, body poses and pixels.

"""
    world_to_camera(cam, R_wb, p_wb, Pw) -> SVector{3}

Express world point `Pw` in the frame of `cam`, mounted on a body at pose
`(R_wb, p_wb)`.
"""
@inline function world_to_camera(cam::MonoCam, R_wb::StaticMatrix{3,3}, p_wb::StaticVector{3},
                                 Pw::StaticVector{3})
    R_bc = rotation(cam.T_bc)
    t_bc = translation(cam.T_bc)
    Pb = R_wb' * (Pw - p_wb)
    return R_bc' * (Pb - t_bc)
end

"""
    project(cam, Pc) -> SVector{2}

Pixel coordinates of a camera-frame point.
"""
@inline function project(cam::MonoCam, Pc::StaticVector{3})
    K = cam.K
    x, y = Pc[1] / Pc[3], Pc[2] / Pc[3]
    return SVector(K[1, 1] * x + K[1, 2] * y + K[1, 3], K[2, 2] * y + K[2, 3])
end

"""
    unproject(cam, uv) -> SVector{3}

Normalised image-plane ray `(x, y, 1)` of a pixel.
"""
@inline function unproject(cam::MonoCam, uv::StaticVector{2})
    K = cam.K
    y = (uv[2] - K[2, 3]) / K[2, 2]
    x = (uv[1] - K[1, 3] - K[1, 2] * y) / K[1, 1]
    return SVector(x, y, one(x))
end

"World pose (rotation, centre) of a camera mounted on body state `x`."
@inline function camera_pose(cam::MonoCam, x::NavState)
    R_wc = x.R * rotation(cam.T_bc)
    c_w = x.p + x.R * translation(cam.T_bc)
    return R_wc, c_w
end

"Mean focal length of a camera, used to convert pixel noise to angles."
focal(cam::MonoCam) = (cam.K[1, 1] + cam.K[2, 2]) / 2

# ---------------------------------------------------------------------------
# Radial-tangential distortion

"""
    distort(cam, xn) -> SVector{2}

Apply the camera's radial-tangential model to normalised coordinates.
"""
@inline function distort(cam::MonoCam, xn::StaticVector{2})
    k1, k2, p1, p2 = cam.D
    x, y = xn[1], xn[2]
    r² = x^2 + y^2
    radial = 1 + k1 * r² + k2 * r²^2
    return SVector(x * radial + 2p1 * x * y + p2 * (r² + 2x^2),
                   y * radial + p1 * (r² + 2y^2) + 2p2 * x * y)
end

"Pixel of normalised coordinates `xn` after distortion."
@inline function distorted_pixel(cam::MonoCam, xn::StaticVector{2})
    d = has_distortion(cam) ? distort(cam, xn) : xn
    K = cam.K
    return SVector(K[1, 1] * d[1] + K[1, 2] * d[2] + K[1, 3], K[2, 2] * d[2] + K[2, 3])
end

"Jacobian of [`distort`](@ref) with respect to the normalised coordinates."
@inline function distort_jacobian(cam::MonoCam, xn::StaticVector{2})
    k1, k2, p1, p2 = cam.D
    x, y = xn[1], xn[2]
    r² = x^2 + y^2
    radial = 1 + k1 * r² + k2 * r²^2
    dr = 2k1 + 4k2 * r²                  # d(radial)/d(r²) · 2
    return SMatrix{2,2,Float64,4}(radial + x * x * dr + 2p1 * y + 6p2 * x,   # ∂x'/∂x
                                  y * x * dr + 2p1 * x + 2p2 * y,            # ∂y'/∂x
                                  x * y * dr + 2p1 * x + 2p2 * y,            # ∂x'/∂y
                                  radial + y * y * dr + 6p1 * y + 2p2 * x)   # ∂y'/∂y
end

"""
    undistort_point(cam, uv; iters=10, tol=1e-12) -> SVector{2}

Map a raw (distorted) pixel to the pixel it would have in the ideal pinhole
camera, inverting the distortion model with Newton's method.
"""
function undistort_point(cam::MonoCam, uv::StaticVector{2}; iters::Int=10, tol::Real=1e-12)
    has_distortion(cam) || return SVector{2,Float64}(uv)
    d = unproject(cam, uv)
    xd = SVector(d[1], d[2])
    x = xd
    for _ in 1:iters
        e = distort(cam, x) - xd
        sum(abs2, e) < tol^2 && break
        x -= distort_jacobian(cam, x) \ e
    end
    return project(cam, SVector(x[1], x[2], 1.0))
end
