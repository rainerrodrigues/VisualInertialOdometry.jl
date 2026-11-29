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
