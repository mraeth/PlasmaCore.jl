@testset "Spectral operators (grad/div/curl) — analytic check" begin
    for N in (16, 32)
        grid = Grid([0.0, 0.0], [2pi, 2pi], [N, N], 2)
        xs = collect(grid.xaxes[1])
        ys = collect(grid.xaxes[2])
        Xg = [x for x in xs, y in ys]
        Yg = [y for x in xs, y in ys]

        phi = ScalarField(sin.(Xg) .* cos.(Yg))

        gradphi = grad(phi, grid)
        @test gradphi isa VectorField
        @test length(gradphi) == 2
        @test isapprox(gradphi[1].data, cos.(Xg) .* cos.(Yg); atol = 1e-9)
        @test isapprox(gradphi[2].data, -sin.(Xg) .* sin.(Yg); atol = 1e-9)
        @test ncomponents(gradphi) == 2

        lap = div(gradphi, grid)
        @test lap isa ScalarField
        @test isapprox(lap.data, -2 .* sin.(Xg) .* cos.(Yg); atol = 1e-9)

        c = curl(gradphi, grid)
        @test c isa ScalarField
        @test isapprox(c.data, zeros(N, N); atol = 1e-9)
    end
end

using FFTW: fft, ifft

@testset "fourier_filter!" begin
    N = (16, 12, 8)
    grid = Grid([0.0, 0.0, 0.0], [2pi, 2pi, 2pi], collect(N), 3)
    data = randn(N...)

    # explicit definition: 3D FFT, zero the bins, inverse
    function explicit(a, remove)
        ahat = fft(a)
        for (axis, bins) in remove, b in bins
            idx = ntuple(d -> d == axis ? b + 1 : Colon(), 3)
            ahat[idx...] .= 0
        end
        return real(ifft(ahat))
    end

    remove = (1 => 7:9, 2 => 5:7)
    f = ScalarField(copy(data))
    @test PlasmaCore.fourier_filter!(f, grid; remove) === f
    @test isapprox(f.data, explicit(data, remove); atol = 1e-13)

    # idempotent, and the removed bins are empty afterwards
    g = copy(f.data)
    PlasmaCore.fourier_filter!(f, grid; remove)
    @test isapprox(f.data, g; atol = 1e-13)
    fh = fft(f.data)
    @test maximum(abs, fh[8:10, :, :]) < 1e-12
    @test maximum(abs, fh[:, 6:8, :]) < 1e-12

    # untouched when the removed bins carry nothing: a pure low mode
    x = collect(grid.xaxes[1])
    low = [sin(x[i]) for i in 1:N[1], j in 1:N[2], k in 1:N[3]]
    h = copy(low)
    PlasmaCore.fourier_filter!(h, grid, (1 => 7:9,))
    @test isapprox(h, low; atol = 1e-13)

    # removing the mean bin on one axis
    m = PlasmaCore.fourier_filter!(copy(data), grid, (3 => 0:0,))
    @test isapprox(m, explicit(data, (3 => 0:0,)); atol = 1e-13)

    @test_throws ArgumentError PlasmaCore.fourier_filter!(copy(data), grid, (4 => 0:0,))
    @test_throws ArgumentError PlasmaCore.fourier_filter!(copy(data), grid, (3 => 7:9,))
end

@testset "spectral workspace cache is keyed by array type" begin
    grid = Grid([0.0, 0.0], [1.0, 1.0], [8, 8], 2)
    a = zeros(8, 8)
    b = view(zeros(8, 8), :, :)    # same shape and eltype, other array type
    @test PlasmaCore._spectral_ws_key(a, grid) != PlasmaCore._spectral_ws_key(b, grid)
    @test PlasmaCore._spectral_ws_key(a, grid) == PlasmaCore._spectral_ws_key(zeros(8, 8), grid)
end

@testset "spectral operators refuse an axis with walls" begin
    lo, hi = [0.0, 0.0], [pi, 2pi]
    g = Grid(lo, hi, [9, 8], 2; boundary = (Mirror(), Periodic()))
    f(x, y) = cos(x) * (1 + sin(y))
    phi = ScalarField([f(x, y) for x in g.xaxes[1], y in g.xaxes[2]])
    E = VectorField([phi, phi])
    # a periodic grid of the same shape and spacing must not share the workspace
    p = Grid(lo, [9pi / 8, 2pi], [9, 8], 2)
    @test p.delta[1] ≈ g.delta[1]
    differentiate(phi, p, 1)
    out, ws = similar(phi.data), PlasmaCore.spectral_workspace(phi.data, g)
    for op in (
        () -> differentiate(phi, g, 1),
        () -> differentiate(phi, g, 1, FD(4)),
        () -> PlasmaCore.differentiate!(out, phi, g, 1, FD(2); negate = true),
        () -> grad(phi, g, (FD(4), Spectral())),
        () -> div(E, g, (FD(4), Spectral())),
        () -> curl(E, g, (FD(4), FD(4))),
        () -> grad(phi, g),
        () -> div(E, g),
        () -> curl(E, g),
        () -> fft_spatial(phi.data, g),
        () -> ifft_spatial(complex(phi.data), g),
        () -> spectral_wavenumbers(phi.data, g, 1),
        () -> spectral_wavenumber_squared(phi, g),
        () -> PlasmaCore.differentiate!(out, phi, ws, 1),
        () -> PlasmaCore.fft_spatial!(complex(out), phi.data, ws),
        () -> PlasmaCore.ifft_spatial!(out, complex(phi.data), ws),
        () -> PlasmaCore.fourier_filter!(copy(phi.data), g, (1 => 4:5,)),
    )
        @test_throws ArgumentError op()
    end
    # the periodic axis works, also next to a finite difference across the walls
    dy = [cos(x) * cos(y) for x in g.xaxes[1], y in g.xaxes[2]]
    @test isapprox(differentiate(phi, g, 2).data, dy; atol = 1e-12)
    @test isapprox(differentiate(phi, g, 2, FD(8)).data, dy; atol = 1e-2)
    d = grad(phi, g, (FD(4, Mirror()), Spectral()))
    @test isapprox(d[2].data, dy; atol = 1e-12) && all(iszero, d[1].data[[1, 9], :])
    @test PlasmaCore.fourier_filter!(copy(phi.data), g, (2 => 4:4,)) ≈ phi.data
    @test spectral_wavenumbers(phi.data, g.delta[1], 1) ≈ spectral_wavenumbers(phi.data, p, 1)
end
