# Dataset readers (EuRoC / ASL format) and TUM trajectory export.

"Rotation matrix of a unit quaternion `(w, x, y, z)`."
function quat_to_rot(w::Real, x::Real, y::Real, z::Real)
    n = sqrt(w^2 + x^2 + y^2 + z^2)
    w, x, y, z = w / n, x / n, y / n, z / n
    return SMatrix{3,3,Float64,9}(1 - 2(y^2 + z^2), 2(x * y + w * z), 2(x * z - w * y),
                                  2(x * y - w * z), 1 - 2(x^2 + z^2), 2(y * z + w * x),
                                  2(x * z + w * y), 2(y * z - w * x), 1 - 2(x^2 + y^2))
end

"Unit quaternion `(w, x, y, z)` with `w ≥ 0` of a rotation matrix."
function rot_to_quat(R::StaticMatrix{3,3})
    t = tr(R)
    if t > 0
        s = 2sqrt(t + 1)
        q = SVector(s / 4, (R[3, 2] - R[2, 3]) / s, (R[1, 3] - R[3, 1]) / s, (R[2, 1] - R[1, 2]) / s)
    elseif R[1, 1] > R[2, 2] && R[1, 1] > R[3, 3]
        s = 2sqrt(1 + R[1, 1] - R[2, 2] - R[3, 3])
        q = SVector((R[3, 2] - R[2, 3]) / s, s / 4, (R[1, 2] + R[2, 1]) / s, (R[1, 3] + R[3, 1]) / s)
    elseif R[2, 2] > R[3, 3]
        s = 2sqrt(1 + R[2, 2] - R[1, 1] - R[3, 3])
        q = SVector((R[1, 3] - R[3, 1]) / s, (R[1, 2] + R[2, 1]) / s, s / 4, (R[2, 3] + R[3, 2]) / s)
    else
        s = 2sqrt(1 + R[3, 3] - R[1, 1] - R[2, 2])
        q = SVector((R[2, 1] - R[1, 2]) / s, (R[1, 3] + R[3, 1]) / s, (R[2, 3] + R[3, 2]) / s, s / 4)
    end
    q = normalize(q)
    return q[1] < 0 ? -q : q
end

"Rows of numbers in a comma-separated file, skipping blank and `#` lines."
function _csv_rows(path::AbstractString)
    rows = Vector{Vector{Float64}}()
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, '#') || !(isdigit(s[1]) || s[1] in "-+.")) && continue
        push!(rows, [parse(Float64, strip(f)) for f in split(s, ',')])
    end
    return rows
end

"""
    read_euroc_imu(path) -> Vector{ImuSample}

IMU samples from an EuRoC `imu0/data.csv` (`timestamp [ns], ω (3), a (3)`),
with time in seconds.
"""
function read_euroc_imu(path::AbstractString)
    return [ImuSample(r[1] * 1e-9, SVector(r[2], r[3], r[4]), SVector(r[5], r[6], r[7])) for r in _csv_rows(path)]
end

"""
    read_euroc_groundtruth(path) -> Vector{Tuple{Float64, NavState}}

Ground truth from an EuRoC `state_groundtruth_estimate0/data.csv`
(`timestamp [ns], p (3), q (w,x,y,z), v (3), b_w (3), b_a (3)`).
"""
function read_euroc_groundtruth(path::AbstractString)
    return map(_csv_rows(path)) do r
        R = quat_to_rot(r[5], r[6], r[7], r[8])
        (r[1] * 1e-9, NavState(R, SVector(r[2], r[3], r[4]), SVector(r[9], r[10], r[11]),
                               SVector(r[12], r[13], r[14]), SVector(r[15], r[16], r[17])))
    end
end

"""
    read_euroc_camera(dir) -> (times::Vector{Float64}, files::Vector{String})

Image timestamps (seconds) and absolute image paths from an EuRoC camera
folder (`cam0/` with `data.csv` and `data/`). Load the images with your
image library (e.g. `FileIO.load`) and pass them to [`process_frame!`](@ref).
"""
function read_euroc_camera(dir::AbstractString)
    times = Float64[]
    files = String[]
    for line in eachline(joinpath(dir, "data.csv"))
        s = strip(line)
        (isempty(s) || startswith(s, '#')) && continue
        f = split(s, ',')
        push!(times, parse(Float64, strip(f[1])) * 1e-9)
        push!(files, joinpath(dir, "data", strip(f[2])))
    end
    return times, files
end

function _yaml_numbers(text::AbstractString, key::AbstractString)
    m = match(Regex(key * raw"\s*:\s*(?:\n\s*[a-z_]+:.*)*?\s*(?:data\s*:\s*)?\[([^\]]*)\]"), text)
    m === nothing && throw(ArgumentError("key `$key` not found"))
    return [parse(Float64, strip(x)) for x in split(m.captures[1], ',') if !isempty(strip(x))]
end

"""
    read_euroc_camera_model(sensor_yaml) -> MonoCam

Camera from an EuRoC/Kalibr `sensor.yaml`: `intrinsics [fu, fv, cu, cv]`,
`distortion_coefficients [k1, k2, p1, p2]` (radtan) and the
camera-to-body extrinsics `T_BS`.
"""
function read_euroc_camera_model(path::AbstractString)
    text = read(path, String)
    fu, fv, cu, cv = _yaml_numbers(text, "intrinsics")
    D = _yaml_numbers(text, "distortion_coefficients")
    T = _yaml_numbers(text, "T_BS")
    length(T) == 16 || throw(ArgumentError("T_BS must have 16 entries"))
    T_bc = SMatrix{4,4,Float64,16}(permutedims(reshape(T, 4, 4)))   # row-major in the file
    return MonoCam(fu, fv, cu, cv; T_bc, dist=Tuple(vcat(D, zeros(4))[1:4]))
end

"""
    write_tum(path, traj)

Write `(t, NavState)` pairs in TUM format (`t x y z qx qy qz qw`), readable
by evo, rpg_trajectory_evaluation and similar tools.
"""
function write_tum(path::AbstractString, traj::AbstractVector{<:Tuple})
    open(path, "w") do io
        println(io, "# timestamp tx ty tz qx qy qz qw")
        for (t, x) in traj
            q = rot_to_quat(x.R)
            println(io, join((t, x.p..., q[2], q[3], q[4], q[1]), ' '))
        end
    end
    return path
end

"""
    read_tum(path) -> Vector{Tuple{Float64, NavState}}

Read a TUM-format trajectory (velocities and biases are zero).
"""
function read_tum(path::AbstractString)
    out = Tuple{Float64,NavState{Float64}}[]
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, '#')) && continue
        v = parse.(Float64, split(s))
        push!(out, (v[1], NavState(R=quat_to_rot(v[8], v[5], v[6], v[7]), p=SVector(v[2], v[3], v[4]))))
    end
    return out
end
