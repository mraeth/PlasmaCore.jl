struct Grid{T,XT,VT,MT,ID,BC}
    xaxes::XT
    vaxes::VT
    max::MT
    min::MT
    delta::MT
    b0::T
    Bdir::Int
    boundary::BC   # one AbstractBoundary per x axis
end

abstract type Cart end
abstract type Polar end

const CartGrid = Grid{T,XT,VT,MT,Cart} where {T,XT,VT,MT}
const PolarGrid = Grid{T,XT,VT,MT,Polar} where {T,XT,VT,MT}

function Adapt.adapt_structure(to, grid::Grid{T,XT,VT,MT,ID,BC}) where {T,XT,VT,MT,ID,BC}
    xaxes = Adapt.adapt(to, grid.xaxes)
    vaxes = Adapt.adapt(to, grid.vaxes)
    maxv = Adapt.adapt(to, grid.max)
    minv = Adapt.adapt(to, grid.min)
    delta = Adapt.adapt(to, grid.delta)
    b0 = Adapt.adapt(to, grid.b0)

    return Grid{typeof(b0),typeof(xaxes),typeof(vaxes),typeof(maxv),ID,BC}(
        xaxes,
        vaxes,
        maxv,
        minv,
        delta,
        b0,
        grid.Bdir,
        grid.boundary,
    )
end

_axis_tuple(axes::Vector) = Tuple(axes)
_meta_vector(values::AbstractVector{T}) where {T} = SVector{length(values),T}(values)

# One boundary per x axis, from a tuple or from one boundary for all axes.
function _x_boundaries(boundary, nx)
    b = boundary isa AbstractBoundary ? ntuple(_ -> boundary, nx) : Tuple(boundary)
    length(b) == nx && all(a -> a isa AbstractBoundary, b) || throw(ArgumentError(
        "boundary = $boundary: need one AbstractBoundary for each of the $nx x axes"))
    return b
end

"""
    Grid(etaMin, etaMax, N, nx, b0 = 1.0, Bdir = 3; type = Cart, boundary = Periodic())

Phase-space grid of `nx` x axes, followed by the velocity axes, on `etaMin` … `etaMax`.
`boundary`: one [`AbstractBoundary`](@ref) per x axis, or one for all of them. A periodic x axis has `N[d]` nodes with
Δ = L/N, the last one at `etaMax[d] - Δ`. An x axis with walls ([`has_walls`](@ref)) has `N[d]` nodes with
Δ = L/(N - 1), the walls `etaMin[d]` and `etaMax[d]` included. Cartesian velocity axes have `N[d]` intervals and
`N[d] + 1` nodes.
"""
function Grid(
    etaMin::Vector{Float64},
    etaMax::Vector{Float64},
    N::Vector{Int64},
    nx::Int64,
    b0 = 1.0::Float64,
    Bdir = 3::Int;
    type = Cart,
    boundary = Periodic(),
)
    boundary = _x_boundaries(boundary, nx)
    walls = findall(has_walls, collect(AbstractBoundary, boundary))
    all(d -> N[d] >= 2, walls) || throw(ArgumentError("an x axis with walls needs at least 2 nodes"))
    intervals = [d in walls ? N[d] - 1 : N[d] for d in eachindex(N)]
    if type == Cart
        delta = (etaMax .- etaMin) ./ intervals
        xaxes = [range(etaMin[i], step = delta[i], length = N[i]) for i = 1:nx]
        vaxes = [
            range(etaMin[i], step = delta[i], length = N[i] + 1) for
            i = (nx+1):length(etaMin)
        ]

        return Grid{
            typeof(b0),
            typeof(_axis_tuple(xaxes)),
            typeof(_axis_tuple(vaxes)),
            typeof(_meta_vector(etaMax)),
            Cart,
            typeof(boundary),
        }(
            _axis_tuple(xaxes),
            _axis_tuple(vaxes),
            _meta_vector(etaMax),
            _meta_vector(etaMin),
            _meta_vector(delta),
            b0,
            Bdir,
            boundary,
        )
    else
        vpmax = etaMax[nx+1]
        deltavp = vpmax / N[nx+1]
        deltaphi = 2pi / N[nx+2]

        delta = vcat((etaMax[1:nx] .- etaMin[1:nx]) ./ intervals[1:nx], [deltavp, deltaphi])

        xaxes = [range(etaMin[i], step = delta[i], length = N[i]) for i = 1:nx]

        vaxes = (
            range(deltavp, step = deltavp, length = N[nx+1]),
            range(0.0, step = deltaphi, length = N[nx+2]),
        )

        return Grid{
            typeof(b0),
            typeof(_axis_tuple(xaxes)),
            typeof(vaxes),
            typeof(_meta_vector(etaMax)),
            Polar,
            typeof(boundary),
        }(
            _axis_tuple(xaxes),
            vaxes,
            _meta_vector(etaMax),
            _meta_vector(etaMin),
            _meta_vector(delta),
            b0,
            Bdir,
            boundary,
        )
    end
end

"""
    has_walls(grid, d) -> Bool

Whether the x axis `d` of the grid has walls on its first and last node.
"""
has_walls(grid::Grid, d::Int) = has_walls(grid.boundary[d])

outer_product(vs) =
    .*([reshape(vs[d], (ntuple(Returns(1), d - 1)..., :)) for d = 1:length(vs)]...)
