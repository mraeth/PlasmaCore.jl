struct DifferentiateContext{KT,ST}
    k::KT
    sizes::ST
    dir::Int
end

Adapt.@adapt_structure DifferentiateContext

@inline function (ctx::DifferentiateContext)(index::Int)
    return compute_derivative_multiplier(ctx, index)
end

@inline function compute_derivative_multiplier(ctx::DifferentiateContext, index::Int)
    idxs = index_1d_to_nd(index, ctx.sizes)
    return im * ctx.k[idxs[ctx.dir]]
end

_refuse_walls(dir) = throw(ArgumentError(
    "x axis $dir of the grid has walls: spectral and periodic finite-difference operators need a periodic axis"))
_check_periodic_axis(grid::Grid, dir) = has_walls(grid, dir) && _refuse_walls(dir)

"""
    spectral_wavenumbers(field_data, grid, dir)
    spectral_wavenumbers(field_data, delta::Real, dir)

Wavenumbers of the FFT of `field_data` along its dimension `dir` (Nyquist set to zero), for the periodic x axis `dir` of
the grid (an axis with walls is refused), or for periodic nodes with the spacing `delta`.
"""
function spectral_wavenumbers(field_data::AbstractArray, grid::Grid, dir::Int)
    1 <= dir <= length(grid.xaxes) ||
        throw(ArgumentError("direction $dir is outside the spatial grid dimensions"))
    _check_periodic_axis(grid, dir)
    return spectral_wavenumbers(field_data, grid.delta[dir], dir)
end
function spectral_wavenumbers(field_data::AbstractArray, delta::Real, dir::Int)
    T = real(eltype(field_data))
    n = size(field_data, dir)
    axis_length = n * delta
    kvec = T.((2pi / axis_length) .* fftfreq(n, n))
    if iseven(n)
        kvec[n÷2+1] = zero(T)
    end
    k = similar(field_data, T, n)
    copyto!(k, kvec)
    return k
end

spatial_ndims(grid::Grid) = length(grid.xaxes)
ncomponents(field::VectorField) = length(field)

# Plans and wavenumbers per x axis; `nothing` on an axis with walls, where no spectral operation is possible.
struct SpectralWorkspace{FB,FP,IP,KT,BK}
    fft_buf::FB
    fwd_plans::FP
    inv_plans::IP
    k::KT
    backend::BK
end

function SpectralWorkspace(arr::AbstractArray, grid::Grid)
    ndims_x = spatial_ndims(grid)
    fft_buf = similar(arr, Complex{eltype(arr)})
    periodic(make) = ntuple(d -> has_walls(grid, d) ? nothing : make(d), ndims_x)
    fwd_plans = periodic(d -> plan_fft!(fft_buf, d))
    inv_plans = periodic(d -> plan_ifft!(fft_buf, d))
    k = periodic(d -> spectral_wavenumbers(arr, grid, d))
    return SpectralWorkspace(fft_buf, fwd_plans, inv_plans, k, backend())
end


# Shared cache for SpectralWorkspace objects keyed by grid shape.
# Key: (array type, size, eltype, ndims_x, delta_tuple, walls per axis); the array type keeps CPU and device workspaces apart
const _spectral_ws_cache = Dict{Any,Any}()
const _spectral_ws_cache_lock = ReentrantLock()

function _spectral_ws_key(arr::AbstractArray, grid::Grid)
    ndims_x = spatial_ndims(grid)
    return (typeof(arr), size(arr), eltype(arr), ndims_x, Tuple(grid.delta[1:ndims_x]),
        map(has_walls, grid.boundary))
end

"""
    spectral_workspace(arr, grid) -> SpectralWorkspace

FFT buffer, in-place plans and wavenumbers for arrays shaped like `arr` on `grid`, cached per
(array type, size, eltype, spatial dimensions, spacing, walls). Pass it to the workspace forms of `differentiate!`,
`div!`, `curl!`, `fft_spatial!` and `ifft_spatial!`, which are allocation-free.
"""
function spectral_workspace(arr::AbstractArray, grid::Grid)
    key = _spectral_ws_key(arr, grid)
    lock(_spectral_ws_cache_lock) do
        get!(() -> SpectralWorkspace(arr, grid), _spectral_ws_cache, key)
    end
end

# FFT derivative along `dir` into `out` with explicit buffer, plans and wavenumbers.
# negate = true gives -d(field)/dx_dir (for E = -∇φ).
function _differentiate_fft!(
    out::AbstractArray,
    field_data::AbstractArray,
    fhat_buf::AbstractArray,
    fwd_plan,
    inv_plan,
    k::AbstractArray,
    dir::Int,
    exec,
    negate::Bool = false,
)
    kernel! = spectral_multiply_kernel!(exec)
    @. fhat_buf = field_data
    fwd_plan * fhat_buf
    ctx = DifferentiateContext(k, size(fhat_buf), dir)
    kernel!(fhat_buf, ctx; ndrange = length(fhat_buf))
    KernelAbstractions.synchronize(exec)
    inv_plan * fhat_buf
    if negate
        @. out = -real(fhat_buf)
    else
        @. out = real(fhat_buf)
    end
    return out
end




# --- Workspace forms (allocation-free, for solvers) -------------------------------------

_ndims_x(ws::SpectralWorkspace) = length(ws.k)
_check_periodic_axis(ws::SpectralWorkspace, dir) = ws.k[dir] === nothing && _refuse_walls(dir)
_check_periodic_axes(x, ndims_x) = foreach(d -> _check_periodic_axis(x, d), 1:ndims_x)

"""
    differentiate!(out, field, ws::SpectralWorkspace, dir; negate = false)

Spectral `∂field/∂x_dir` (or its negative) into `out` with the given workspace.
"""
function differentiate!(out, field, ws::SpectralWorkspace, dir::Int; negate::Bool = false)
    _check_periodic_axis(ws, dir)
    _differentiate_fft!(_field_data(out), _field_data(field), ws.fft_buf, ws.fwd_plans[dir],
        ws.inv_plans[dir], ws.k[dir], dir, ws.backend, negate)
    return out
end

_spectral_derivative(ws::SpectralWorkspace) = (o, f, d, neg) -> differentiate!(o, f, ws, d; negate = neg)

"""
    div!(out, field::VectorField, ws::SpectralWorkspace, temp)

Spectral divergence into `out`; `temp` is a scratch array shaped like `out`.
"""
div!(out::AbstractArray, field::VectorField, ws::SpectralWorkspace, temp::AbstractArray) =
    _div!(_spectral_derivative(ws), out, field, temp, _ndims_x(ws))

"""
    curl!(out::NTuple{3}, field::VectorField, ws::SpectralWorkspace, temp)

Spectral curl into the three arrays `out` (layout as in [`curl`](@ref)); `temp` is a scratch array.
"""
curl!(out::NTuple{3}, field::VectorField, ws::SpectralWorkspace, temp::AbstractArray) =
    _curl!(_spectral_derivative(ws), out, field, temp, _ndims_x(ws))

"""
    fft_spatial!(dst, src, ws::SpectralWorkspace)

Forward FFT of `src` over the spatial dimensions into the complex array `dst`.
"""
function fft_spatial!(dst::AbstractArray, src::AbstractArray, ws::SpectralWorkspace)
    _check_periodic_axes(ws, _ndims_x(ws))
    @. ws.fft_buf = src
    for d = 1:_ndims_x(ws)
        ws.fwd_plans[d] * ws.fft_buf
    end
    dst .= ws.fft_buf
    return dst
end

"""
    ifft_spatial!(dst, src, ws::SpectralWorkspace)

Inverse FFT of `src` over the spatial dimensions; the real part is written to `dst`.
"""
function ifft_spatial!(dst::AbstractArray, src::AbstractArray, ws::SpectralWorkspace)
    _check_periodic_axes(ws, _ndims_x(ws))
    @. ws.fft_buf = src
    for d = 1:_ndims_x(ws)
        ws.inv_plans[d] * ws.fft_buf
    end
    @. dst = real(ws.fft_buf)
    return dst
end

# --- Derivative operators ------------------------------------------------------------

abstract type DerivativeOperator end

"""
    Spectral()

FFT derivative along one axis, which must be periodic in the grid. The default operator of `differentiate`, `grad`,
`div` and `curl`.
"""
struct Spectral <: DerivativeOperator end

_differentiate_op!(out, f, grid, dir, ::Spectral, negate) =
    differentiate!(out, f, spectral_workspace(f, grid), dir; negate)

spatial_fft_dims(grid::Grid) = Tuple(1:spatial_ndims(grid))

function fft_spatial(data::AbstractArray, grid::Grid)
    _check_periodic_axes(grid, spatial_ndims(grid))
    return fft(data, spatial_fft_dims(grid))
end

function ifft_spatial(data::AbstractArray, grid::Grid)
    _check_periodic_axes(grid, spatial_ndims(grid))
    return ifft(data, spatial_fft_dims(grid))
end

function spectral_wavenumber_views(field::ScalarField, grid::Grid)
    ndims_x = spatial_ndims(grid)
    ndims_data = ndims(field.data)
    return ntuple(ndims_x) do dir
        reshape(
            spectral_wavenumbers(field.data, grid, dir),
            ntuple(d -> d == dir ? size(field.data, dir) : 1, ndims_data),
        )
    end
end

function spectral_wavenumber_squared(field::ScalarField, grid::Grid)
    kviews = spectral_wavenumber_views(field, grid)
    k2 = fill!(similar(field.data, eltype(field.data)), zero(eltype(field.data)))
    for kview in kviews
        k2 .+= kview .^ 2
    end
    return k2
end

"""
    curl_hat!(out, fieldhat, kviews)

Curl in Fourier space: `out` and `fieldhat` are tuples of transformed components, `kviews` the
wavenumbers per spatial axis reshaped for broadcasting (see `spectral_wavenumber_views`).
"""
function curl_hat!(out, fieldhat, kviews)
    ndims_x = length(kviews)
    ncomp = length(fieldhat)
    if ndims_x == 1
        kx = kviews[1]
        if ncomp == 2
            @. out[1] = -(im * kx * fieldhat[2])
            @. out[2] = im * kx * fieldhat[1]
            return out
        elseif ncomp == 3
            fill!(out[1], 0)
            @. out[2] = -(im * kx * fieldhat[3])
            @. out[3] = im * kx * fieldhat[2]
            return out
        end
    elseif ndims_x == 2
        kx, ky = kviews[1], kviews[2]
        if ncomp == 3
            @. out[1] = im * ky * fieldhat[3]
            @. out[2] = -(im * kx * fieldhat[3])
            @. out[3] = im * kx * fieldhat[2] - im * ky * fieldhat[1]
            return out
        end
    elseif ndims_x == 3
        kx, ky, kz = kviews[1], kviews[2], kviews[3]
        if ncomp == 3
            @. out[1] = im * ky * fieldhat[3] - im * kz * fieldhat[2]
            @. out[2] = im * kz * fieldhat[1] - im * kx * fieldhat[3]
            @. out[3] = im * kx * fieldhat[2] - im * ky * fieldhat[1]
            return out
        end
    end
    throw(
        ArgumentError(
            "unsupported spectral curl layout for $ndims_x spatial dimensions and $ncomp components",
        ),
    )
end
