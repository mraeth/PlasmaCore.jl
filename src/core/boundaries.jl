# Boundary conditions along one axis, shared by the derivative operators here and the
# advection in consumer packages (bslLD).

"""
    AbstractBoundary

Supertype of the boundary conditions along one axis: [`Periodic`](@ref), [`Mirror`](@ref), and the ones a consumer
package adds (bslLD's `PointMirror`). The derivative operators accept `Periodic` and `Mirror` only.
"""
abstract type AbstractBoundary end

"""
    Periodic()

Periodic axis: values beyond the last node wrap around to the first.
"""
struct Periodic <: AbstractBoundary end

"""
    Mirror()

Even reflection about the first and last node (the node fold `… 3, 2 | 1 … n | n-1, n-2 …`),
as for the density of a specularly reflected distribution. The walls sit on the end nodes.
"""
struct Mirror <: AbstractBoundary end
