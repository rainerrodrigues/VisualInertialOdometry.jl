# Offline cleaning of recorded IMU logs with KaosCleaner.
module VisualInertialOdometryKaosCleanerExt

using VisualInertialOdometry: VisualInertialOdometry, ImuSample
using StaticArrays: SVector
import KaosCleaner

_seconds(x::Real) = Float64(x)
_seconds(x::KaosCleaner.Timestamp) = x.ns * 1e-9

"""
    clean_imu_log(path; time="t", gyro=("gx","gy","gz"), accel=("ax","ay","az"),
                  time_unit="s", outliers="hampel", outlier_window=7,
                  outlier_threshold=nothing, impute="interpolate", resample=nothing,
                  options...) -> Vector{ImuSample}

Load and clean an IMU log with KaosCleaner, then convert it to `ImuSample`s
sorted by time. Column names are the cleaned (snake_case) names. Outliers are
turned into missing values by `outliers` (any KaosCleaner method), filled by
time-aware `impute`, and the log is optionally put on a fixed grid with
`resample` (e.g. `"5ms"`). `time_unit` ("s", "ms", "us" or "ns") is the unit
of the numeric time column; sample times are returned in seconds on the same
origin. Extra keywords go to `KaosCleaner.CleanOptions`.
"""
function VisualInertialOdometry.clean_imu_log(path::AbstractString; time::AbstractString="t",
                                 gyro=("gx", "gy", "gz"), accel=("ax", "ay", "az"),
                                 time_unit::AbstractString="s",
                                 outliers::Union{Nothing,String}="hampel", outlier_window::Int=7,
                                 outlier_threshold=nothing, impute="interpolate",
                                 resample=nothing, options...)
    cols = String[gyro..., accel...]
    epoch = Dict(String(time) => String(time_unit))   # KaosCleaner needs a timestamp column
    opts = KaosCleaner.CleanOptions(; time_column=String(time), epoch,
                                    outliers=outliers === nothing ? nothing : Dict(c => outliers for c in cols),
                                    outlier_window, outlier_threshold,
                                    impute=impute === nothing ? nothing : Dict(c => impute for c in cols),
                                    resample, options...)
    df = KaosCleaner.load_dataset(path, opts)
    KaosCleaner.clean_dataset!(df, opts)
    names_ = names(df)
    for c in (time, cols...)
        c in names_ || throw(ArgumentError("column $c not found after cleaning; columns are: $(join(names_, ", "))"))
    end
    out = ImuSample{Float64}[]
    for row in eachrow(df)
        vals = (row[c] for c in cols)
        any(ismissing, vals) && continue
        ismissing(row[time]) && continue
        push!(out, ImuSample{Float64}(_seconds(row[time]),
                                      SVector{3,Float64}(row[gyro[1]], row[gyro[2]], row[gyro[3]]),
                                      SVector{3,Float64}(row[accel[1]], row[accel[2]], row[accel[3]])))
    end
    sort!(out; by=s -> s.t)
    return out
end

end
