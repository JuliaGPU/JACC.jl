import LinearAlgebra
using ..JACCTestCommon: axpy, dot, seq_axpy, seq_dot

function rand_jacc(dims; type::Type{T} = FloatType) where {T}
    return JACC.to_device(round.(rand(T, dims) * 100))
end

"""
    @skipped_testset name reason

Register `name` as a visibly skipped testset, for the `else` branch of a
backend gate. Excluding a testset at the source level leaves no trace in the
report, so a green run reads as coverage it does not have.

The reason goes in the testset name because that is the only part ReTest
prints at default verbosity — a nested testset shows only under `verbose = 9`,
and `@test_skip` never evaluates its argument. The `@test_skip` itself supplies
the Broken count, so the skip is visible to a machine as well as a reader.
"""
macro skipped_testset(name, reason)
    label = Expr(
        :string, "$(name) (skipped on ", :(JACC.backend), ": $(reason))")
    return quote
        @testset $label begin
            @test_skip $reason
        end
    end
end

@testset "backend" begin
    @test JACC.get_backend(JACC.backend) == JACC.default_backend()
    @test JACC.get_backend_type(JACC.backend) == JACC.default_backend_type()
end

@testset "array" begin
    # zeros
    N = 10
    x = JACC.zeros(N)
    @test eltype(x) == FloatType
    @test zeros(N)≈JACC.to_host(x) rtol=1e-5

    function add_one(i, x)
        @inbounds x[i] += 1
    end

    JACC.parallel_for(N, add_one, x)
    @test ones(N)≈JACC.to_host(x) rtol=1e-5

    # ones
    N = 10
    x = JACC.ones(N)
    @test eltype(x) == FloatType
    @test ones(N)≈JACC.to_host(x) rtol=1e-5

    function minus_one(i, x)
        @inbounds x[i] -= 1
    end

    JACC.parallel_for(N, minus_one, x)
    @test zeros(N)≈JACC.to_host(x) rtol=1e-5

    # fill
    N = 10
    x = JACC.fill(10.0, N)
    @test fill(10.0, N)≈JACC.to_host(x) rtol=1e-5
    fill!(x, 22.2)
    @test fill(22.2, N)≈JACC.to_host(x) rtol=1e-5

    # array
    x = JACC.array(10)
    @test ndims(x) == 1
    @test length(x) == 10
    @test eltype(x) == JACC.default_float()
    x = JACC.array(Float32, 10)
    @test size(x) == (10,)
    @test eltype(x) == Float32
    a = JACC.array(5, 4)
    b = JACC.array((5, 4))
    @test ndims(a) == 2
    @test size(a) == size(b)
    @test eltype(a) == JACC.default_float()
    x = JACC.array(; type = Int, dims = 10)
    @test eltype(x) == Int
    @test ndims(x) == 1
    x = JACC.array(; type = Complex{Float32}, dims = (5, 5, 5))
    @test ndims(x) == 3
    @test eltype(x) == Complex{Float32}
    @test size(x) == (5, 5, 5)

    # Copy from host using the backend's configured storage policy.
    h = ones(Float32, 10)
    x = JACC.array(h)
    @test JACC.to_host(x) == h
end

@testset "transfer!" begin
    N = 10
    d = JACC.array(Float32, N)
    h1 = rand(Float32, N)
    h2 = zeros(Float32, N)
    # transfer host to device
    @test JACC.transfer!(d, h1) === d
    @test h1 == JACC.to_host(d)

    # transfer device to host
    @test JACC.transfer!(h2, d) === h2
    @test h1 == h2

    # non equal axes will throw an argument error.
    @test_throws ArgumentError JACC.transfer!(zeros(Float32, 3), JACC.ones(Float32, 2))
    @test_throws ArgumentError JACC.transfer!(zeros(Float32, 3), JACC.ones(Float32, 4))

    # mismatching element types or dim should throw a method error
    @test_throws MethodError JACC.transfer!(zeros(Int32, 3), JACC.ones(Float32, 3))
    @test_throws MethodError JACC.transfer!(zeros(Float32, 3, 1), JACC.ones(Float32, 3))

    # transfer! with views should work as expected
    d = JACC.ones(Float32, 10)
    h1 = rand(Float32, 10)
    h2 = zeros(Float32, 10)
    JACC.transfer!(view(d, 6:8), view(h1, 2:4))
    @test [ones(Float32, 5); h1[2:4]; ones(Float32, 2);] == JACC.to_host(d)
    JACC.transfer!(view(h2, 6:8), view(d, 6:8))
    @test [zeros(Float32, 5); h1[2:4]; zeros(Float32, 2);] == h2

    # 2D
    md = JACC.zeros(Float32, 10, 10)
    mh = rand(Float32, 10, 10)
    JACC.transfer!(md, mh)
    @test mh == JACC.to_host(md)
    md = JACC.zeros(Float32, 10, 10)
    JACC.transfer!(view(md, 6:8, 6:8), view(mh, 2:4, 2:4))
    mh2 = zeros(Float32, 10, 10)
    copyto!(view(mh2, 6:8, 6:8), view(mh, 2:4, 2:4))
    @test mh2 == JACC.to_host(md)
end

@testset "VectorAddLambda" begin
    function f(i, a)
        @inbounds a[i] += 5.0
    end

    alpha = 2.5

    N = 10
    dims = (N)
    a = round.(rand(Float32, dims) * 100)
    a_expected = a .+ 5.0

    a_device = JACC.to_device(a)
    JACC.parallel_for(N, f, a_device)

    @test JACC.to_host(a_device)≈a_expected rtol=1e-5
end

@testset "AXPY" begin
    alpha = 2.5

    N = 10
    # Generate random vectors x and y of length N for the interval [0, 100]
    x = round.(rand(Float32, N) * 100)
    y = round.(rand(Float32, N) * 100)
    alpha = 2.5

    x_device = JACC.to_device(x)
    y_device = JACC.to_device(y)
    JACC.parallel_for(N, axpy, alpha, x_device, y_device)

    x_expected = x
    seq_axpy(N, alpha, x_expected, y)

    @test JACC.to_host(x_device)≈x_expected rtol=1e-1
end

# using Cthulhu
@testset "AtomicCounter" begin
    function axpy_counter!(i, alpha, x, y, counter)
        @inbounds x[i] += alpha * y[i]
        JACC.@atomic counter[1] += 1
    end

    N = Int32(10)
    # Generate random vectors x and y of length N for the interval [0, 100]
    alpha = 2.5

    x = JACC.to_device(round.(rand(Float32, N) * 100))
    y = JACC.to_device(round.(rand(Float32, N) * 100))
    counter = JACC.to_device(Int32[0])
    JACC.parallel_for(N, axpy_counter!, alpha, x, y, counter; name = "axpy")

    @test JACC.to_host(counter)[1] == N

    # TODO: clean this up
    # counter = JACC.zeros((1,1,1))
    # try
    #     JACC.parallel_for(N,
    #         (i, counter) -> begin
    #             JACC.@atomic counter[1,1,1] += 1.0
    #         end,
    #         counter)
    # catch err
    #     code_warntype(err; interactive = true)
    # end
    # @test Base.Array(counter)[1,1,1] == N
end

@testset "AtomicSwap" begin
    function swap_ids!(i, a, olds)
        @inbounds olds[i] = JACC.@atomicswap a[1] = i
    end

    N = 1000
    a = JACC.to_device(Int32[0])
    olds = JACC.zeros(Int32, N)
    JACC.parallel_for(N, swap_ids!, a, olds)

    # every written value and 0 show up exactly once
    @test sort([JACC.to_host(olds); JACC.to_host(a)]) == 0:N
end

@testset "AtomicReplace" begin
    # item i replaces a[1] with i if a[1] is still 0
    function replace_once!(i, a, olds, wins)
        r = JACC.@atomicreplace a[1] 0 => i
        @inbounds olds[i] = r.old
        r.success && JACC.@atomic wins[1] += 1
    end

    # the first item to run wins; a[1] never returns to 0, so all others fail
    N = 1000
    a = JACC.to_device(Int32[0])
    olds = JACC.zeros(Int32, N)
    wins = JACC.to_device(Int32[0])
    JACC.parallel_for(N, replace_once!, a, olds, wins)
    w = JACC.to_host(a)[1]
    olds_h = JACC.to_host(olds)

    @test JACC.to_host(wins)[1] == 1       # exactly one success
    @test 1 <= w <= N                      # winner's id
    @test olds_h[w] == 0                   # the winner found 0
    @test count(==(w), olds_h) == N - 1    # all the others found w
end

@testset "reduce" begin
    a = JACC.to_device([1 for i in 1:10])
    @test JACC.parallel_reduce(a) == 10
    @test JACC.parallel_reduce(min, a; name = "1D_array_min") == 1
    reducer = JACC.reducer(;
        type = eltype(a), range = JACC.array_size(a), op = +)
    reducer(a)
    @test JACC.get_result(reducer) == 10
    a2 = JACC.ones(Int, (2, 2))
    @test JACC.parallel_reduce(min, a2) == 1
    reducer = JACC.reducer(eltype(a2), JACC.array_size(a2), min)
    reducer(a2)
    @test JACC.get_result(reducer) == 1
    reducer(a2) do i, j, a
        a[i, j]
    end
    @test JACC.get_result(reducer) == 1

    SIZE = 1000
    ah = randn(FloatType, SIZE)
    ad = JACC.to_device(ah)
    mxd = JACC.parallel_reduce(SIZE, (i, a) -> a[i], ad; op = max, init = -Inf)
    @test mxd == maximum(ah)
    mxd = JACC.parallel_reduce(max, ad)
    @test mxd == maximum(ah)
    mnd = JACC.parallel_reduce(
        SIZE, (i, a) -> a[i], ad; op = min, init = Inf, name = "1D_min")
    @test mnd == minimum(ah)
    mnd = JACC.parallel_reduce(min, ad)
    @test mnd == minimum(ah)

    ah2 = randn(FloatType, (SIZE, SIZE))
    ad2 = JACC.to_device(ah2)
    mxd = JACC.parallel_reduce(
        (SIZE, SIZE), (i, j, a) -> a[i, j], ad2; op = max, init = -Inf)
    @test mxd == maximum(ah2)
    mxd = JACC.parallel_reduce(max, ad2)
    @test mxd == maximum(ah2)
    mnd = JACC.parallel_reduce(
        (SIZE, SIZE), (i, j, a) -> a[i, j], ad2; op = min, init = Inf)
    @test mnd == minimum(ah2)
    mnd = JACC.parallel_reduce(min, ad2)
    @test mnd == minimum(ah2)

    if FloatType != Float32
        SIZE = 10
        x = round.(rand(Float64, SIZE, SIZE) * 100)
        y = round.(rand(Float64, SIZE, SIZE) * 100)
        alpha = 2.5
        dx = JACC.to_device(x)
        dy = JACC.to_device(y)
        res = JACC.parallel_reduce((SIZE, SIZE), dot, dx, dy)
        @test res≈seq_dot(SIZE, SIZE, x, y) rtol=1e-1
    end
end

@testset "reduce-mp" begin
    a = JACC.ones(Int8, 150)
    @test JACC.parallel_reduce(a) != 150 # Int8 can only go up to 127
    @test JACC.parallel_reduce(a; type = Int32) == 150

    b = JACC.to_device(round.(rand(Float16, 100) * 100))
    @test JACC.parallel_reduce(min, b; type = JACC.default_float()) ≈ minimum(JACC.to_host(b))
end

@testset "reduce-ND" begin
    Nend = JACC.backend == "metal" ? 5 : 7
    for N in 3:Nend
        dims = ntuple(_ -> 3, N)
        ah = randn(FloatType, dims)
        ad = JACC.to_device(ah)
        reducer = JACC.reducer(FloatType, dims)
        reducer(ad; name = string(N) * "-D_array_sum")
        @test JACC.get_result(reducer) ≈ sum(ah)

        p = JACC.parallel_reduce(dims, ad) do args...
            id = (args[1:(end - 1)])
            a = args[end]
            elem = a[id...]
            return elem * elem
        end
        @test p ≈ LinearAlgebra.dot(ah, ah)

        mxd = JACC.parallel_reduce(dims,
            (args...) -> begin
                id = (args[1:(end - 1)])
                a = args[end]
                return a[id...]
            end,
            ad; op = max, init = -Inf)
        @test mxd == maximum(ah)

        mnd = JACC.parallel_reduce(min, ad)
        @test mnd == minimum(ah)
    end
end

@testset "reduce-empty" begin
    a = JACC.ones(FloatType, 4)
    @test JACC.parallel_reduce(0, (i, a) -> a[i], a) == 0
    @test JACC.parallel_reduce(
        0, (i, a) -> a[i], a; op = max, init = FloatType(-1)) == -1
    @test JACC.parallel_reduce(JACC.zeros(FloatType, 0)) == 0
    @test JACC.parallel_reduce(max, JACC.zeros(FloatType, 0)) ==
          typemin(FloatType)
    res = JACC.parallel_reduce(JACC.launch_spec(), 0, (i, a) -> a[i], a)
    @test JACC.to_host(res)[] == 0

    b = JACC.ones(FloatType, 4, 4)
    for dims in ((0, 4), (4, 0))
        @test JACC.parallel_reduce(dims, (i, j, b) -> b[i, j], b) == 0
        res = JACC.parallel_reduce(
            JACC.launch_spec(), dims, (i, j, b) -> b[i, j], b)
        @test JACC.to_host(res)[] == 0
    end

    c = JACC.ones(FloatType, 4, 4, 4)
    @test JACC.parallel_reduce((4, 0, 4), (i, j, k, c) -> c[i, j, k], c) == 0

    reducer = JACC.reducer(; type = FloatType, range = 4)
    reducer((i, a) -> a[i], a)
    @test JACC.get_result(reducer) == 4
    reducer.range = 0
    reducer((i, a) -> a[i], a)
    @test JACC.get_result(reducer) == 0
end

@testset "LaunchSpec" begin
    # 1D
    N = 100
    dims = (N)
    a = round.(rand(Float32, dims) * 100)
    a_expected = a .+ 5.0
    a_device = JACC.to_device(a)
    JACC.parallel_for(JACC.launch_spec(; threads = 1000), N, a_device) do i, a
        @inbounds a[i] += 5.0
    end
    @test JACC.to_host(a_device)≈a_expected rtol=1e-5
    a_expected = a_expected .+ 5.0
    JACC.parallel_for(; range = N, args = (a_device,),
        f = (i, a) -> begin
            @inbounds a[i] += 5.0
        end, threads = 1000,
        sync = false, name = "kw_args")
    JACC.synchronize()
    @test JACC.to_host(a_device)≈a_expected rtol=1e-5

    # 2D
    A = JACC.ones(Float32, N, N)
    B = JACC.ones(Float32, N, N)
    C = JACC.zeros(Float32, N, N)
    JACC.parallel_for(JACC.launch_spec(; threads = (16, 16)),
        (N, N), (i, j, A, B, C) -> begin
            @inbounds C[i, j] = A[i, j] + B[i, j]
        end,
        A, B, C; name = "launch_spec")
    C_expected = Float32(2.0) .* ones(Float32, N, N)
    @test JACC.to_host(C)≈C_expected rtol=1e-5

    # 3D
    A = JACC.ones(Float32, N, N, N)
    B = JACC.ones(Float32, N, N, N)
    C = JACC.zeros(Float32, N, N, N)
    JACC.parallel_for(JACC.launch_spec(; threads = (4, 4, 4)),
        (N, N, N), (i, j, k, A, B,
            C) -> begin
            @inbounds C[i, j, k] = A[i, j, k] + B[i, j, k]
        end,
        A, B, C)
    C_expected = Float32(2.0) .* ones(Float32, N, N, N)
    @test JACC.to_host(C)≈C_expected rtol=1e-5

    # One spec for a small range and then a larger one
    spec = JACC.launch_spec()
    for n in (10, 5000)
        a = JACC.zeros(Float32, n)
        JACC.parallel_for(spec, n, a) do i, a
            @inbounds a[i] = i
        end
        @test JACC.to_host(a) == Float32.(1:n)
    end
    spec = JACC.launch_spec()
    for n in (8, 100)
        a = JACC.zeros(Float32, n, n)
        JACC.parallel_for(spec, (n, n), a) do i, j, a
            @inbounds a[i, j] = i + j
        end
        @test JACC.to_host(a) == Float32[i + j for i in 1:n, j in 1:n]
    end
    spec = JACC.launch_spec()
    for n in (4, 40)
        a = JACC.zeros(Float32, n, n, n)
        JACC.parallel_for(spec, (n, n, n), a) do i, j, k, a
            @inbounds a[i, j, k] = i + j + k
        end
        @test JACC.to_host(a) ==
              Float32[i + j + k for i in 1:n, j in 1:n, k in 1:n]
    end

    # A launch bound: the result is the same, whatever the backend does with it
    a = JACC.zeros(Float32, 1000)
    JACC.parallel_for(JACC.launch_spec(; maxthreads = 64), 1000, a) do i, a
        @inbounds a[i] = i
    end
    @test JACC.to_host(a) == Float32.(1:1000)
    C = JACC.zeros(Float32, N, N)
    JACC.parallel_for(JACC.launch_spec(; maxthreads = 64), (N, N),
        (i, j, C) -> begin
            @inbounds C[i, j] = i + j
        end, C)
    @test JACC.to_host(C) == Float32[i + j for i in 1:N, j in 1:N]
    C = JACC.zeros(Float32, 20, 20, 20)
    JACC.parallel_for(JACC.launch_spec(; maxthreads = 64), (20, 20, 20),
        (i, j, k, C) -> begin
            @inbounds C[i, j, k] = i + j + k
        end, C)
    @test JACC.to_host(C) ==
          Float32[i + j + k for i in 1:20, j in 1:20, k in 1:20]

    # reduce
    a = JACC.ones(N)
    res = JACC.parallel_reduce(JACC.launch_spec(), a)
    @test JACC.to_host(res)[] == N
    res = JACC.parallel_reduce(JACC.launch_spec(), N, (i, a) -> a[i], a)
    @test JACC.to_host(res)[] == N
    res = JACC.parallel_reduce(;
        range = N, f = (i, a) -> begin
            a[i]
        end, args = (a,), sync = false)
    JACC.synchronize()
    @test JACC.to_host(res)[] == N
    res = JACC.parallel_reduce(JACC.launch_spec(), max, a)
    JACC.synchronize()
    @test JACC.to_host(res)[] == 1
    res = JACC.parallel_reduce(JACC.launch_spec(), min, a)
    JACC.synchronize()
    @test JACC.to_host(res)[] == 1
    res = JACC.parallel_reduce(
        JACC.launch_spec(), N, (i, a) -> a[i], a; op = max, init = -Inf)
    @test JACC.to_host(res)[] == 1
    a2 = JACC.ones(N, N)
    res = JACC.parallel_reduce(JACC.launch_spec(), a2)
    @test JACC.to_host(res)[] == N * N
    res = JACC.parallel_reduce(
        JACC.launch_spec(), (N, N), (i, j, a) -> a[i, j], a2)
    @test JACC.to_host(res)[] == N * N
    res = JACC.parallel_reduce(JACC.launch_spec(), min, a2)
    @test JACC.to_host(res)[] == 1
    res = JACC.parallel_reduce(
        JACC.launch_spec(), (N, N), (i, j, a) -> a[i, j],
        a2; op = max, init = -Inf, name = "launch_spec_reduce")
    @test JACC.to_host(res)[] == 1
end

if JACC.backend in ["oneapi", "cuda", "amdgpu", "metal"]
    @testset "scan" begin
        # basic accumulate
        N = 20
        row_counts = rand(1:10, N)
        row_starts = JACC.to_device(row_counts)
        row_ends = JACC.to_device(row_counts)
        JACC.Experimental.parallel_scan(N, JACC.to_device(row_counts), row_starts,
                row_ends) do i, partial, final, counts, starts, ends
            if final
                starts[i] = partial[]
            end
            partial[] += counts[i]
            if final
                ends[i] = partial[]
            end
        end
        @test JACC.to_host(row_ends) == accumulate(+, row_counts)

        # reverse accumulate
        if JACC.backend != "metal" # can't do StepRange
            row_ends = JACC.to_device(row_counts)
            JACC.Experimental.parallel_scan(N:-1:1, row_ends) do i, partial, final, ends
                partial[] += ends[i]
                if final
                    ends[i] = partial[]
                end
            end
            @test JACC.to_host(row_ends) == accumulate(+, row_counts[N:-1:1])[N:-1:1]
        end

        # kokkos example
        N = 300 # testing with more than one block
        in_scan = JACC.zeros(Int64, N)
        ex_scan = JACC.zeros(Int64, N)
        result = JACC.Experimental.parallel_scan(N, in_scan, ex_scan;
                init = zero(Int64)) do i, partial_sum, is_final, in_scan, ex_scan
            @inbounds begin
                if is_final
                    ex_scan[i] = partial_sum[]
                end
                partial_sum[] += (i - 1)
                if is_final
                    in_scan[i] = partial_sum[]
                end
            end
        end
        @test result == cld(N * (N - 1), 2)
        @test JACC.to_host(in_scan) == accumulate(+, i - 1 for i in 1:N)

        # array form
        N = 1000
        a = JACC.to_device(Int32.(1:N))
        @test JACC.Experimental.parallel_scan(a) == sum(1:N)
        @test JACC.to_host(a) == accumulate(+, 1:N)
        a = JACC.to_device(Int32.(1:N))
        @test JACC.Experimental.parallel_scan(a; inclusive = false) == sum(1:N)
        @test JACC.to_host(a) == accumulate(+, 0:(N - 1))
        a = JACC.to_device(Int32[3, 1, 4, 1, 5, 9, 2, 6])
        @test JACC.Experimental.parallel_scan(max, a; init = Int32(0)) == 9
        @test JACC.to_host(a) == [3, 3, 4, 4, 5, 9, 9, 9]
    end
end

if JACC.backend != "oneapi"
    @testset "shared" begin
        N = 100
        alpha = 2.5
        x = JACC.ones(N)
        x_shared = JACC.ones(N)
        y = rand_jacc(N)

        function scal(i, x, y, alpha)
            @inbounds x[i] = y[i] * alpha
        end

        function scal_shared(i, x, y, alpha)
            y_shared = JACC.shared(y)
            @inbounds x[i] = y_shared[i] * alpha
        end

        # 1D kernel, 1D array
        JACC.parallel_for(N, scal, x, y, alpha)
        JACC.parallel_for(N, scal_shared, x_shared, y, alpha)
        @test isapprox(JACC.to_host(x), JACC.to_host(x_shared); rtol = 1e-8)
        spec = JACC.launch_spec(threads = 32)
        JACC.parallel_for(spec, N, scal_shared, x_shared, y, alpha)
        @test isapprox(JACC.to_host(x), JACC.to_host(x_shared); rtol = 1e-8)

        n = 10
        S = (n, n)
        A = JACC.zeros(S)
        A_shared = JACC.zeros(S)
        B = rand_jacc(S)

        function scal(i, j, A, B, alpha)
            @inbounds A[i, j] = B[i, j] * alpha
        end

        function scal_shared(i, j, A, B, alpha)
            B_shared = JACC.shared(B)
            @inbounds A[i, j] = B_shared[i, j] * alpha
        end

        # 2D kernel, 2D array
        JACC.parallel_for(S, scal, A, B, alpha)
        JACC.parallel_for(S, scal_shared, A_shared, B, alpha)
        @test isapprox(JACC.to_host(A), JACC.to_host(A_shared); rtol = 1e-8)
        spec = JACC.launch_spec(threads = (4, 4))
        JACC.parallel_for(spec, S, scal_shared, A_shared, B, alpha)
        @test isapprox(JACC.to_host(A), JACC.to_host(A_shared); rtol = 1e-8)
        spec = JACC.launch_spec(threads = (4, 2))
        JACC.parallel_for(spec, S, scal_shared, A_shared, B, alpha)
        @test isapprox(JACC.to_host(A), JACC.to_host(A_shared); rtol = 1e-8)
        spec = JACC.launch_spec(threads = (2, 4))
        JACC.parallel_for(spec, S, scal_shared, A_shared, B, alpha)
        @test isapprox(JACC.to_host(A), JACC.to_host(A_shared); rtol = 1e-8)

        # 2D kernel, 1D array
        A = JACC.zeros(S)
        A_shared = JACC.zeros(S)
        b = rand_jacc(n)
        JACC.parallel_for(S, A, b, alpha) do i, j, A, b, alpha
            @inbounds A[i, j] = b[i]
        end
        JACC.parallel_for(S, A_shared, b, alpha) do i, j, A, b, alpha
            b_shared = JACC.shared(b)
            @inbounds A[i, j] = b_shared[i]
        end
        @test isapprox(JACC.to_host(A), JACC.to_host(A_shared); rtol = 1e-8)
        spec = JACC.launch_spec(threads = (4, 4))
        JACC.parallel_for(spec, S, A_shared, b, alpha) do i, j, A, b, alpha
            b_shared = JACC.shared(b)
            @inbounds A[i, j] = b_shared[i]
        end
        @test isapprox(JACC.to_host(A), JACC.to_host(A_shared); rtol = 1e-8)
        spec = JACC.launch_spec(threads = (4, 2))
        JACC.parallel_for(spec, S, A_shared, b, alpha) do i, j, A, b, alpha
            b_shared = JACC.shared(b)
            @inbounds A[i, j] = b_shared[i]
        end
        @test isapprox(JACC.to_host(A), JACC.to_host(A_shared); rtol = 1e-8)
        spec = JACC.launch_spec(threads = (2, 4))
        JACC.parallel_for(spec, S, A_shared, b, alpha) do i, j, A, b, alpha
            b_shared = JACC.shared(b)
            @inbounds A[i, j] = b_shared[i]
        end
        @test isapprox(JACC.to_host(A), JACC.to_host(A_shared); rtol = 1e-8)

        function test_sync()
            ix = JACC.zeros(Int, N)
            spec = JACC.launch_spec(; threads = N, sync = true)
            JACC.parallel_for(spec, N, ix) do i, x
                shared_mem = JACC.shared(x)
                shared_mem[i] = i
                JACC.sync_workgroup()
                if i > 50
                    shared_mem[i] = shared_mem[i - 50]
                end
                x[i] = shared_mem[i]
            end
            ix_h = JACC.to_host(ix)
            for i in [1, 10, 25, 50]
                @test ix_h[i] == i
                @test ix_h[i + 50] == i
            end
        end
        test_sync()
        test_sync()
    end
else
    @testset "shared" begin
        N = 100
        alpha = 2.5
        x = JACC.ones(N)
        x_shared = JACC.ones(N)
        y = rand_jacc(N)

        function scal(i, x, y, alpha)
            @inbounds x[i] = y[i] * alpha
        end

        function scal_shared(i, x, y, alpha)
            y_shared = JACC.shared(y)
            @inbounds x[i] = y_shared[i] * alpha
        end

        # 1D kernel, 1D array
        JACC.parallel_for(N, scal, x, y, alpha)
        JACC.parallel_for(N, scal_shared, x_shared, y, alpha)
        @test isapprox(JACC.to_host(x), JACC.to_host(x_shared); rtol = 1e-8)
    end
end

@testset "JACC.BLAS" begin
    x = ones(1_000)
    y = ones(1_000)
    jx = JACC.ones(1_000)
    jy = JACC.ones(1_000)
    alpha = 2.0

    seq_axpy(1_000, alpha, x, y)
    ref_result = seq_dot(1_000, x, y)

    JACC.BLAS.axpy(1_000, alpha, jx, jy)
    jresult = JACC.BLAS.dot(1_000, jx, jy)

    @test jresult≈ref_result rtol=1e-8

    x = ones(1_000)
    y = ones(1_000)
    y1 = y * 2
    jx = JACC.ones(1_000)
    jy = JACC.ones(1_000)
    jy1 = jy * 2
    alpha = 2.0

    function seq_scal(N, alpha, x)
        for i in 1:N
            @inbounds x[i] = alpha * x[i]
        end
    end

    function seq_asum(N, x)
        r = 0.0
        for i in 1:N
            @inbounds r += abs(x[i])
        end
        return r
    end

    function seq_nrm2(N, x)
        sum_sq = 0.0
        for i in 1:N
            @inbounds sum_sq += x[i] * x[i]
        end
        r = sqrt(sum_sq)
        return r
    end

    function seq_swap(N, x, y1)
        for i in 1:N
            @inbounds t = x[i]
            @inbounds x[i] = y1[i]
            @inbounds y1[i] = t
        end
    end

    ref_result = seq_axpy(1_000, alpha, x, y)
    ref_result = seq_dot(1_000, x, y)
    JACC.BLAS.axpy(1_000, alpha, jx, jy)
    jresult = JACC.BLAS.dot(1_000, jx, jy)
    @test jresult≈ref_result rtol=1e-8

    seq_scal(1_000, alpha, x)
    JACC.BLAS.scal(1_000, alpha, jx)
    @test x≈JACC.to_host(jx) rtol=1e-8

    seq_axpy(1_000, alpha, x, y)
    JACC.BLAS.axpy(1_000, alpha, jx, jy)
    @test x≈JACC.to_host(jx) atol=1e-8

    r1 = seq_dot(1_000, x, y)
    r2 = JACC.BLAS.dot(1_000, jx, jy)
    @test r1≈r2 atol=1e-8

    r1 = seq_asum(1_000, x)
    r2 = JACC.BLAS.asum(1_000, jx)
    @test r1≈r2 atol=1e-8
    r1 = seq_nrm2(1_000, x)
    r2 = JACC.BLAS.nrm2(1_000, jx)
    @test r1≈r2 atol=1e-8

    xi = [1.0, -7.0, 3.0, 7.0, -2.0]
    @test JACC.BLAS.iamax(5, JACC.array(xi)) == argmax(abs.(xi)) == 2
    xi = collect(range(-1.0, 1.0; length = 1_000)) .* 3
    @test JACC.BLAS.iamax(1_000, JACC.array(xi)) == argmax(abs.(xi))
    @test JACC.BLAS.iamax(0, JACC.array(xi)) == 0

    seq_swap(1_000, x, y1)
    JACC.BLAS.swap(1_000, jx, jy1)
    @test x == JACC.to_host(jx)
    @test y1 == JACC.to_host(jy1)

    function seq_rot(N, x, y, c, s)
        for i in 1:N
            @inbounds xi = x[i]
            @inbounds x[i] = c * xi + s * y[i]
            @inbounds y[i] = -s * xi + c * y[i]
        end
    end

    xr = collect(1.0:1000.0)
    yr = collect(1000.0:-1.0:1.0)
    jxr = JACC.array(xr)
    jyr = JACC.array(yr)
    c, s = cos(pi / 6), sin(pi / 6)
    sq_before = xr .^ 2 .+ yr .^ 2

    seq_rot(1_000, xr, yr, c, s)
    JACC.BLAS.rot(1_000, jxr, jyr, c, s)
    @test xr≈JACC.to_host(jxr) rtol=1e-5
    @test yr≈JACC.to_host(jyr) rtol=1e-5
    # A rotation is norm-preserving; it is not if y is updated from the new x.
    # This must read the device result -- checking the sequential arrays proves nothing.
    @test sq_before≈JACC.to_host(jxr) .^ 2 .+ JACC.to_host(jyr) .^ 2 rtol=1e-5

    # Both degenerate branches must return rather than throw.
    for (a, b) in ((3.0, 4.0), (4.0, -3.0), (3.0, 0.0), (0.0, -4.0))
        r, z, c1, s1 = JACC.BLAS.rotg(a, b)
        @test abs(r)≈hypot(a, b) rtol=1e-8
        @test c1^2 + s1^2≈1.0 rtol=1e-8
        @test isfinite(z)
        # rot with the rotg output must give (r, 0)
        @test c1 * a + s1 * b≈r rtol=1e-8
        @test -s1 * a + c1 * b≈0.0 atol=1e-8
    end

    # H must zero y1 and satisfy H * inv(D) * H' == inv(D_new)
    tol = sqrt(eps(JACC.default_float()))
    for (d1, d2, x1, y1) in ((1.0, 1.0, 3.0, 4.0), (2.0, 1.0, 4.0, 3.0),
        (1.0, 1.0, 3.0, 0.0), (1e-10, 1.0, 1.0, 1.0), (1e10, 1.0, 1.0, 1.0))
        d1n, d2n, x1n, (f, h11, h21, h12, h22) = JACC.BLAS.rotmg(d1, d2, x1, y1)
        @test h11 * x1 + h12 * y1≈x1n rtol=tol
        @test h21 * x1 + h22 * y1≈0.0 atol=tol
        @test h11^2 / d1 + h12^2 / d2≈1 / d1n rtol=tol
        @test h21^2 / d1 + h22^2 / d2≈1 / d2n rtol=tol
    end
    @test JACC.BLAS.rotmg(-1.0, 1.0, 3.0, 4.0)[4][1] == -1.0

    # rotm: flags 0 and 1 use the implied entries of H, -2 is the identity
    for (p, h) in (((-1.0, 2.0, 3.0, 4.0, 5.0), (2.0, 3.0, 4.0, 5.0)),
        ((0.0, 9.0, 3.0, 4.0, 9.0), (1.0, 3.0, 4.0, 1.0)),
        ((1.0, 2.0, 9.0, 9.0, 5.0), (2.0, -1.0, 1.0, 5.0)),
        ((-2.0, 9.0, 9.0, 9.0, 9.0), (1.0, 0.0, 0.0, 1.0)))
        xd = JACC.array([1.0, 2.0])
        yd = JACC.array([3.0, 4.0])
        JACC.BLAS.rotm(2, xd, yd, p)
        @test JACC.to_host(xd)≈h[1] .* [1.0, 2.0] .+ h[3] .* [3.0, 4.0] rtol=tol
        @test JACC.to_host(yd)≈h[2] .* [1.0, 2.0] .+ h[4] .* [3.0, 4.0] rtol=tol
    end
end

@testset "Add-2D" begin
    function add!(i, j, A, B, C)
        @inbounds C[i, j] = A[i, j] + B[i, j]
    end

    M = 10
    N = 10
    A = JACC.ones(Float32, M, N)
    B = JACC.ones(Float32, M, N)
    C = JACC.zeros(Float32, M, N)

    JACC.parallel_for((M, N), add!, A, B, C)

    C_expected = Float32(2.0) .* ones(Float32, M, N)
    @test JACC.to_host(C)≈C_expected rtol=1e-5
end

@testset "Add-2D imbalanced" begin
    function add!(i, j, A, B, C)
        @inbounds C[i, j] = A[i, j] + B[i, j]
    end

    for (M, N) in ((1024, 16), (16, 1024))
        C_expected = Float32(2.0) .* ones(Float32, M, N)

        A = JACC.ones(Float32, M, N)
        B = JACC.ones(Float32, M, N)

        C = JACC.zeros(Float32, M, N)
        JACC.parallel_for((M, N), add!, A, B, C)
        @test JACC.to_host(C)≈C_expected rtol=1e-5

        C_spec = JACC.zeros(Float32, M, N)
        JACC.parallel_for(JACC.launch_spec(), (M, N), add!, A, B, C_spec)
        @test JACC.to_host(C_spec)≈C_expected rtol=1e-5
    end
end

@testset "Add-3D" begin
    function add!(i, j, k, A, B, C)
        @inbounds C[i, j, k] = A[i, j, k] + B[i, j, k]
    end

    L = 10
    M = 10
    N = 10
    A = JACC.ones(Float32, L, M, N)
    B = JACC.ones(Float32, L, M, N)
    C = JACC.zeros(Float32, L, M, N)

    JACC.parallel_for((L, M, N), add!, A, B, C)

    C_expected = Float32(2.0) .* ones(Float32, L, M, N)
    @test JACC.to_host(C)≈C_expected rtol=1e-5
end

@testset "Add-empty" begin
    function add1!(i, a)
        @inbounds a[i] += 1
    end

    function add2!(i, j, a)
        @inbounds a[i, j] += 1
    end

    function add3!(i, j, k, a)
        @inbounds a[i, j, k] += 1
    end

    a = JACC.zeros(Float32, 4)
    JACC.parallel_for(0, add1!, a)
    JACC.parallel_for(JACC.launch_spec(), 0, add1!, a)
    JACC.parallel_for(JACC.launch_spec(; threads = 1000), 0, add1!, a)
    @test JACC.to_host(a) == zeros(Float32, 4)

    b = JACC.zeros(Float32, 4, 4)
    for dims in ((0, 4), (4, 0))
        JACC.parallel_for(dims, add2!, b)
        JACC.parallel_for(JACC.launch_spec(), dims, add2!, b)
    end
    @test JACC.to_host(b) == zeros(Float32, 4, 4)

    spec = JACC.launch_spec()
    JACC.parallel_for(spec, (4, 0), add2!, b)
    JACC.parallel_for(spec, (4, 4), add2!, b)
    @test JACC.to_host(b) == ones(Float32, 4, 4)

    c = JACC.zeros(Float32, 4, 4, 4)
    for dims in ((0, 4, 4), (4, 0, 4), (4, 4, 0))
        JACC.parallel_for(dims, add3!, c)
        JACC.parallel_for(JACC.launch_spec(), dims, add3!, c)
    end
    @test JACC.to_host(c) == zeros(Float32, 4, 4, 4)
end

@inline function init_add(N)
    dims = ntuple(_ -> 3, N)
    A = JACC.ones(Float32, dims)
    B = JACC.ones(Float32, dims)
    C = JACC.zeros(Float32, dims)
    return dims, A, B, C
end

@testset "Add-ND" begin
    let N = 4
        dims, A, B, C = init_add(N)
        JACC.parallel_for(dims, A, B, C) do i1, i2, i3, i4, A, B, C
            id = CartesianIndex(i1, i2, i3, i4)
            C[id] = A[id] + B[id]
        end
        C_expected = Float32(2.0) .* ones(Float32, dims)
        @test JACC.to_host(C)≈C_expected rtol=1e-5
    end

    let N = 5
        dims, A, B, C = init_add(N)
        JACC.parallel_for(dims, A, B, C) do i1, i2, i3, i4, i5, A, B, C
            id = CartesianIndex(i1, i2, i3, i4, i5)
            C[id] = A[id] + B[id]
        end
        C_expected = Float32(2.0) .* ones(Float32, dims)
        @test JACC.to_host(C)≈C_expected rtol=1e-5
    end

    let N = 6
        dims, A, B, C = init_add(N)
        JACC.parallel_for(dims, A, B, C) do i1, i2, i3, i4, i5, i6, A, B, C
            id = CartesianIndex(i1, i2, i3, i4, i5, i6)
            C[id] = A[id] + B[id]
        end
        C_expected = Float32(2.0) .* ones(Float32, dims)
        @test JACC.to_host(C)≈C_expected rtol=1e-5
    end

    let N = 7
        dims, A, B, C = init_add(N)
        JACC.parallel_for(
            dims, A, B, C) do i1, i2, i3, i4, i5, i6, i7, A, B, C
            id = CartesianIndex(i1, i2, i3, i4, i5, i6, i7)
            C[id] = A[id] + B[id]
        end
        C_expected = Float32(2.0) .* ones(Float32, dims)
        @test JACC.to_host(C)≈C_expected rtol=1e-5
    end
end

@testset "do" begin
    L = 10
    M = 10
    N = 10

    # 1D
    a = round.(rand(Float32, N) * 100)
    a_expected = a .+ 5.0

    a_device = JACC.to_device(a)
    JACC.parallel_for(N, a_device; name = "do_for") do i, a
        @inbounds a[i] += 5.0
    end
    @test JACC.to_host(a_device)≈a_expected rtol=1e-5

    a_device = JACC.to_device(a)
    res = JACC.parallel_reduce(N, a_device) do i, a
        a[i] * a[i]
    end
    @test res≈seq_dot(N, a, a) rtol=1e-1

    res = JACC.parallel_reduce(N, a_device; op = min, init = Inf) do i, a
        a[i]
    end
    @test res ≈ minimum(a)

    # 2D
    A2 = JACC.ones(Float32, M, N)
    B2 = JACC.ones(Float32, M, N)
    C2 = JACC.zeros(Float32, M, N)
    JACC.parallel_for((M, N), A2, B2, C2) do i, j, A, B, C
        @inbounds C[i, j] = A[i, j] + B[i, j]
    end
    C2_expected = Float32(2.0) .* ones(Float32, M, N)
    @test JACC.to_host(C2)≈C2_expected rtol=1e-5

    res = JACC.parallel_reduce((M, N), A2, B2; name = "do_reduce") do i, j, a, b
        a[i, j] * b[i, j]
    end
    @test res≈seq_dot(M, N, JACC.to_host(A2), JACC.to_host(B2)) rtol=1e-1

    res = JACC.parallel_reduce((M, N), A2; op = min, init = Inf) do i, j, a
        a[i]
    end
    @test res ≈ 1

    # 3D
    A3 = JACC.ones(Float32, L, M, N)
    B3 = JACC.ones(Float32, L, M, N)
    C3 = JACC.zeros(Float32, L, M, N)

    JACC.parallel_for((L, M, N), A3, B3, C3) do i, j, k, A, B, C
        @inbounds C[i, j, k] = A[i, j, k] + B[i, j, k]
    end

    C3_expected = Float32(2.0) .* ones(Float32, L, M, N)
    @test JACC.to_host(C3)≈C3_expected rtol=1e-5

    # 1D
    N = 100
    a = round.(rand(Float32, N) * 100)
    a_expected = a .+ 5.0
    a_device = JACC.to_device(a)
    JACC.parallel_for(JACC.launch_spec(; threads = 1000), N, a_device) do i, a
        @inbounds a[i] += 5.0
    end
    @test JACC.to_host(a_device)≈a_expected rtol=1e-5

    # 2D
    A = JACC.ones(Float32, N, N)
    B = JACC.ones(Float32, N, N)
    C = JACC.zeros(Float32, N, N)
    JACC.parallel_for(JACC.launch_spec(; threads = (16, 16)),
        (N, N), A, B, C) do i, j, A, B, C
        @inbounds C[i, j] = A[i, j] + B[i, j]
    end
    C_expected = Float32(2.0) .* ones(Float32, N, N)
    @test JACC.to_host(C)≈C_expected rtol=1e-5

    # 3D
    A = JACC.ones(Float32, N, N, N)
    B = JACC.ones(Float32, N, N, N)
    C = JACC.zeros(Float32, N, N, N)
    JACC.parallel_for(JACC.launch_spec(; threads = (4, 4, 4)),
        (N, N, N), A, B, C) do i, j, k, A, B, C
        @inbounds C[i, j, k] = A[i, j, k] + B[i, j, k]
    end
    C_expected = Float32(2.0) .* ones(Float32, N, N, N)
    @test JACC.to_host(C)≈C_expected rtol=1e-5
end

@testset "macro" begin
    add5! = (i, a) -> a[i] += 5.0;
    L = 10
    M = 10
    N = 10

    # 1D
    a_device = rand_jacc(N)
    a_host = JACC.to_host(a_device)
    a_expected = a_host .+ 5.0
    JACC.@parallel_for name="macro_for" range=N add5!(a_device)
    @test JACC.to_host(a_device) ≈ a_expected rtol=1e-5

    a_device = JACC.to_device(a_host)
    ret = JACC.@parallel_reduce name="macro_reduce" range=N dot(a_device, a_device)
    res = JACC.to_host(ret)[]
    @test res ≈ seq_dot(N, a_host, a_host) rtol=1e-1

    ret = JACC.@parallel_reduce range=N op=min init=Inf JACC.elem_access(a_device)
    res = JACC.to_host(ret)[]
    @test res ≈ minimum(a_host)

    ret = JACC.@parallel_reduce op=min a_device
    res = JACC.to_host(ret)[]
    @test res ≈ minimum(a_host)

    # 2D
    A2 = JACC.ones(M, N)
    B2 = JACC.ones(M, N)
    C2 = JACC.zeros(M, N)
    matrix_sum = (i, j, A, B, C) -> C[i, j] = A[i, j] + B[i, j]
    JACC.@parallel_for range=(M, N) matrix_sum(A2, B2, C2)
    C2_expected = Float32(2.0) .* ones(Float32, M, N)
    @test JACC.to_host(C2) ≈ C2_expected rtol=1e-5

    ret = JACC.@parallel_reduce range=(M, N) dot(A2, B2)
    res = JACC.to_host(ret)[]
    @test res ≈ seq_dot(M, N, JACC.to_host(A2), JACC.to_host(B2)) rtol=1e-5

    ret = JACC.@parallel_reduce range=(M, N) op=min init=Inf JACC.elem_access(A2)
    res = JACC.to_host(ret)[]
    @test res ≈ 1

    ret = JACC.@parallel_reduce range=(3:8, 3:8) A2
    res = JACC.to_host(ret)[]
    @test res ≈ 36
end

@testset "UnitRange" begin
    a = JACC.zeros(10)

    JACC.parallel_for(2:9, a) do i, a
        a[i] = 1.0
    end
    a_host = JACC.to_host(a)
    @test a_host[2:9] ≈ ones(8)
    @test a_host[1] == 0.0
    @test a_host[10] == 0.0

    A = JACC.zeros(10, 10)

    JACC.parallel_for((2:9, 2:9), A) do i, j, A
        A[i, j] = 1.0
    end
    A_host = JACC.to_host(A)
    @test A_host[2:9, 2:9] ≈ ones(8, 8)
    @test A_host[1, :] ≈ zeros(10)
    @test A_host[10, :] ≈ zeros(10)
    @test A_host[:, 1] ≈ zeros(10)
    @test A_host[:, 10] ≈ zeros(10)

    res = JACC.parallel_reduce(a; range = 3:8)
    @test res ≈ 6.0

    res = JACC.parallel_reduce(A; range = (3:8, 3:8))
    @test res ≈ 36.0
end

if JACC.backend != "metal"
    @testset "StepRange" begin
        a = JACC.zeros(10)

        JACC.parallel_for(2:9, a) do i, a
            a[i] = 1.0
        end
        JACC.parallel_for(
            range = 2:2:8, f = (i, a) -> a[i] = 2.0, args = (a,), threads = 8)
        a_host = JACC.to_host(a)
        @test a_host[1] == 0.0
        @test a_host[10] == 0.0
        @test a_host[2:2:8] ≈ 2.0 .* ones(4)
        @test a_host[3:2:7] ≈ ones(3)

        A = JACC.zeros(10, 10)

        JACC.parallel_for((2:9, 2:9), A) do i, j, A
            A[i, j] = 1.0
        end
        JACC.parallel_for(
            range = (2:2:8, 2:2:8), f = (i, j, a) -> a[i, j] = 2.0,
            args = (A,), threads = (8, 8))
        A_host = JACC.to_host(A)
        @test A_host[2:2:8, 2:2:8] ≈ 2.0 .* ones(4, 4)
        @test A_host[3:2:7, 3:2:7] ≈ ones(3, 3)
        @test A_host[1, :] ≈ zeros(10)
        @test A_host[10, :] ≈ zeros(10)
        @test A_host[:, 1] ≈ zeros(10)
        @test A_host[:, 10] ≈ zeros(10)

        ret = JACC.@parallel_reduce range=2:3:8 op=min JACC.elem_access(a)
        res = JACC.to_host(ret)[]
        @test res ≈ 1.0

        ret = JACC.parallel_reduce(;
            range = 2:2:8, f = JACC.elem_access, args = (a,), sync = false)
        JACC.synchronize()
        res = JACC.to_host(ret)[]
        @test res ≈ 8.0

        ret = JACC.@parallel_reduce range=(2:3:8, 2:3:8) op=min JACC.elem_access(A)
        res = JACC.to_host(ret)[]
        @test res ≈ 1.0

        ret = JACC.parallel_reduce(;
            range = (2:2:8, 2:2:8), f = JACC.elem_access, args = (A,), sync = false)
        JACC.synchronize()
        res = JACC.to_host(ret)[]
        @test res ≈ 32.0
    end
else
    @skipped_testset "StepRange" "no recorded reason"
end

@testset "CG" begin
    function matvecmul(i, a1, a2, a3, x, y, SIZE)
        if i == 1
            y[i] = a2[i] * x[i] + a1[i] * x[i + 1]
        elseif i == SIZE
            y[i] = a3[i] * x[i - 1] + a2[i] * x[i]
        elseif i > 1 && i < SIZE
            y[i] = a3[i] * x[i - 1] + a2[i] * +x[i] + a1[i] * +x[i + 1]
        end
    end

    SIZE = 10
    a0 = JACC.ones(SIZE)
    a1 = JACC.ones(SIZE)
    a2 = JACC.ones(SIZE)
    r = JACC.ones(SIZE)
    p = JACC.ones(SIZE)
    s = JACC.zeros(SIZE)
    x = JACC.zeros(SIZE)
    r_old = JACC.zeros(SIZE)
    r_aux = JACC.zeros(SIZE)
    a1 = a1 * 4
    r = r * 0.5
    p = p * 0.5
    cond = 1.0

    while cond[1, 1] >= 1e-14
        r_old = copy(r)

        JACC.parallel_for(SIZE, matvecmul, a0, a1, a2, p, s, SIZE)

        alpha0 = JACC.parallel_reduce(SIZE, dot, r, r)
        alpha1 = JACC.parallel_reduce(SIZE, dot, p, s)

        alpha = alpha0 / alpha1
        negative_alpha = alpha * -1.0

        JACC.parallel_for(SIZE, axpy, negative_alpha, r, s)
        JACC.parallel_for(SIZE, axpy, alpha, x, p)

        beta0 = JACC.parallel_reduce(SIZE, dot, r, r)
        beta1 = JACC.parallel_reduce(SIZE, dot, r_old, r_old)
        beta = beta0 / beta1

        r_aux = copy(r)

        JACC.parallel_for(SIZE, axpy, beta, r_aux, p)
        ccond = JACC.parallel_reduce(SIZE, dot, r, r)
        cond = ccond

        p = copy(r_aux)
    end
    @test cond[1, 1] <= 1e-14
end

@testset "LBM" begin
    function lbm_kernel(x, y, f, f1, f2, t, w, cx, cy, SIZE)
        u = 0.0
        v = 0.0
        p = 0.0
        x_stream = 0
        y_stream = 0

        if x > 1 && x < SIZE && y > 1 && y < SIZE
            for k in 1:9
                @inbounds x_stream = x - cx[k]
                @inbounds y_stream = y - cy[k]
                ind = (k - 1) * SIZE * SIZE + x * SIZE + y
                iind = (k - 1) * SIZE * SIZE + x_stream * SIZE + y_stream
                @inbounds f[floor(Int, ind)] = f1[floor(Int, iind)]
            end
            for k in 1:9
                ind = (k - 1) * SIZE * SIZE + x * SIZE + y
                @inbounds p = p[1, 1] + f[ind]
                @inbounds u = u[1, 1] + f[ind] * cx[k]
                @inbounds v = v[1, 1] + f[ind] * cy[k]
            end
            u = u / p
            v = v / p
            for k in 1:9
                @inbounds cu = cx[k] * u + cy[k] * v
                @inbounds feq = w[k] * p *
                                (1.0 + 3.0 * cu + cu * cu -
                                 1.5 * ((u * u) + (v * v)))
                ind = (k - 1) * SIZE * SIZE + x * SIZE + y
                @inbounds f2[floor(Int, ind)] = f[floor(Int, ind)] *
                                                (1.0 - 1.0 / t) + feq * 1 / t
            end
        end
    end

    function lbm_threads(f, f1, f2, t, w, cx, cy, SIZE)
        Threads.@sync Threads.@threads for x in 1:SIZE
            for y in 1:SIZE
                u = 0.0
                v = 0.0
                p = 0.0
                x_stream = 0
                y_stream = 0

                if x > 1 && x < SIZE && y > 1 && y < SIZE
                    for k in 1:9
                        @inbounds x_stream = x - cx[k]
                        @inbounds y_stream = y - cy[k]
                        ind = (k - 1) * SIZE * SIZE + x * SIZE + y
                        iind = (k - 1) * SIZE * SIZE + x_stream * SIZE +
                               y_stream
                        @inbounds f[trunc(Int, ind)] = f1[trunc(Int, iind)]
                    end
                    for k in 1:9
                        ind = (k - 1) * SIZE * SIZE + x * SIZE + y
                        @inbounds p = p[1, 1] + f[ind]
                        @inbounds u = u[1, 1] + f[ind] * cx[k]
                        @inbounds v = v[1, 1] + f[ind] * cy[k]
                    end
                    u = u / p
                    v = v / p
                    for k in 1:9
                        @inbounds cu = cx[k] * u + cy[k] * v
                        @inbounds feq = w[k] * p *
                                        (1.0 + 3.0 * cu + cu * cu -
                                         1.5 * ((u * u) + (v * v)))
                        ind = (k - 1) * SIZE * SIZE + x * SIZE + y
                        @inbounds f2[trunc(Int, ind)] = f[trunc(Int, ind)] *
                                                        (1.0 - 1.0 / t) +
                                                        feq * 1 / t
                    end
                end
            end
        end
    end

    SIZE = 10
    f = ones(SIZE * SIZE * 9) .* 2.0
    f1 = ones(SIZE * SIZE * 9) .* 3.0
    f2 = ones(SIZE * SIZE * 9) .* 4.0
    cx = zeros(Int, 9)
    cy = zeros(Int, 9)
    cx[1] = 0
    cy[1] = 0
    cx[2] = 1
    cy[2] = 0
    cx[3] = -1
    cy[3] = 0
    cx[4] = 0
    cy[4] = 1
    cx[5] = 0
    cy[5] = -1
    cx[6] = 1
    cy[6] = 1
    cx[7] = -1
    cy[7] = 1
    cx[8] = -1
    cy[8] = -1
    cx[9] = 1
    cy[9] = -1
    w = ones(9)
    t = 1.0

    df = JACC.to_device(f)
    df1 = JACC.to_device(f1)
    df2 = JACC.to_device(f2)
    dcx = JACC.to_device(cx)
    dcy = JACC.to_device(cy)
    dw = JACC.to_device(w)

    JACC.parallel_for(
        (SIZE, SIZE), lbm_kernel, df, df1, df2, t, dw, dcx, dcy, SIZE)

    lbm_threads(f, f1, f2, t, w, cx, cy, SIZE)

    @test f2≈JACC.to_host(df2) rtol=1e-1
end

if JACC.backend != "metal"
    @testset "Multi" begin
        # Unidimensional arrays
        SIZE = 13
        x1 = round.(rand(FloatType, SIZE) * 100)
        y1 = round.(rand(FloatType, SIZE) * 100)
        alpha = 2.5
        dx1 = JACC.Multi.array(x1)
        dy1 = JACC.Multi.array(y1)
        JACC.Multi.parallel_for(SIZE, alpha, dx1, dy1) do i, alpha, x, y
            x[i] += alpha * y[i]
        end
        x1_expected = x1
        seq_axpy(SIZE, alpha, x1_expected, y1)
        @test JACC.to_host(dx1)≈x1_expected rtol=1e-1
        res = JACC.Multi.parallel_reduce(SIZE, dot, dx1, dy1)
        @test res≈seq_dot(SIZE, x1_expected, y1) rtol=1e-1

        # Multidimensional arrays
        SIZE = 13
        x2 = round.(rand(FloatType, SIZE, SIZE) * 100)
        y2 = round.(rand(FloatType, SIZE, SIZE) * 100)
        alpha = 2.5
        dx2 = JACC.Multi.array(x2)
        dy2 = JACC.Multi.array(y2)
        JACC.Multi.parallel_for(
            (SIZE, SIZE), alpha, dx2, dy2) do i, j, alpha, x, y
            x[i, j] += alpha * y[i, j]
        end
        x2_expected = x2
        seq_axpy(SIZE, SIZE, alpha, x2_expected, y2)
        @test JACC.to_host(dx2)≈x2_expected rtol=1e-1
        res = JACC.Multi.parallel_reduce((SIZE, SIZE), dot, dx2, dy2)
        @test res≈seq_dot(SIZE, SIZE, x2_expected, y2) rtol=1e-1

        # Ghost elements
        dx1 = JACC.Multi.array(x1_expected, ghost_dims = 1)
        @test JACC.to_host(dx1) == x1_expected
        dx2 = JACC.Multi.array(x2_expected, ghost_dims = 1)
        @test JACC.to_host(dx2) == x2_expected

        # 2D stretch
        for (M, N) in ((256, 256), (257, 16), (1000, 16), (1000, 300))
            A_h = ones(FloatType, (M, N))
            A = JACC.Multi.array(A_h)
            res = JACC.Multi.parallel_reduce((M, N), JACC.elem_access, A)
            @test res ≈ sum(A_h)
        end

        # ghost elements (1D)
        SIZE = 1000
        da1g = JACC.Multi.array(zeros(Int, SIZE); ghost_dims = 1)
        JACC.Multi.parallel_for(SIZE, da1g) do i, a
            ind = JACC.Multi.ghost_shift(i, a)
            a[ind] = JACC.Multi.device_id(a)
        end
        JACC.Multi.sync_ghost_elems!(da1g)
        JACC.Multi.parallel_for(SIZE, da1g) do i, a
            ind = JACC.Multi.ghost_shift(i, a)
            dev = JACC.Multi.device_id(a)
            if dev != 1
                a[ind] = a[ind - 1]
            end
        end
        a1g = JACC.to_host(da1g)
        part_len = JACC.Multi.part_length(da1g)
        for p in 1:(JACC.Multi.ndev() - 1)
            @test a1g[p * part_len] == p
            @test a1g[p * part_len + 1] == p
            @test a1g[p * part_len + 2] == p + 1
        end

        # ghost elements (2D)
        M = 13
        da2g = JACC.Multi.array(zeros(Int, M, SIZE); ghost_dims = 1)
        JACC.Multi.parallel_for((M, SIZE), da2g) do i, j, a
            si, sj = JACC.Multi.ghost_shift((i, j), a)
            a[si, sj] = JACC.Multi.device_id(a)
        end
        JACC.Multi.sync_ghost_elems!(da2g)
        JACC.Multi.parallel_for((M, SIZE), da2g) do i, j, a
            si, sj = JACC.Multi.ghost_shift((i, j), a)
            if JACC.Multi.device_id(a) != 1
                a[si, sj] = a[si, sj - 1]
            end
        end
        a2g = JACC.to_host(da2g)
        part_len = JACC.Multi.part_length(da2g)
        for p in 1:(JACC.Multi.ndev() - 1)
            for i in 1:M
                @test a2g[i, p * part_len] == p
                @test a2g[i, p * part_len + 1] == p
                @test a2g[i, p * part_len + 2] == p + 1
            end
        end
    end

    @testset "CG Multi" begin
        # HPCG example
        function matvecmul(i, a1, a2, a3, x, y, ndev)
            ind = JACC.Multi.ghost_shift(i, a1)
            dev_id = JACC.Multi.device_id(a1)
            if dev_id == 1 && ind == 1
                y[ind] = a2[ind] * x[ind] + a1[ind] * x[ind + 1]
            elseif dev_id == ndev && ind == length(y)
                y[ind] = a3[ind] * x[ind - 1] + a2[ind] * x[ind]
            else
                y[ind] = a3[ind] * x[ind - 1] + a2[ind] * x[ind] +
                         a1[ind] * x[ind + 1]
            end
        end

        SIZE = 13
        # Initialization of inputs
        a1 = ones(FloatType, SIZE)
        a2 = ones(FloatType, SIZE)
        a3 = ones(FloatType, SIZE)
        r = ones(FloatType, SIZE)
        p = ones(FloatType, SIZE)
        s = zeros(FloatType, SIZE)
        x = zeros(FloatType, SIZE)
        r_old = zeros(FloatType, SIZE)
        r_aux = zeros(FloatType, SIZE)
        a2 = a2 * 4
        r = r * FloatType(0.5)
        p = p * FloatType(0.5)
        cond = FloatType(1.0)
        ndev = JACC.Multi.ndev()
        gja1 = JACC.Multi.array(a1; ghost_dims = 1)
        gja2 = JACC.Multi.array(a2; ghost_dims = 1)
        gja3 = JACC.Multi.array(a3; ghost_dims = 1)
        jr = JACC.Multi.array(r)
        jp = JACC.Multi.array(p)
        gjp = JACC.Multi.array(p; ghost_dims = 1)
        js = JACC.Multi.array(s)
        gjs = JACC.Multi.array(s; ghost_dims = 1)
        jx = JACC.Multi.array(x)
        jr_old = JACC.Multi.array(r_old)
        jr_aux = JACC.Multi.array(r_aux)
        # HPCG Algorithm
        while cond >= 1e-14
            JACC.Multi.copy!(jr_old, jr)
            JACC.Multi.parallel_for(
                SIZE, matvecmul, gja1, gja2, gja3, gjp, gjs, ndev)
            JACC.Multi.sync_ghost_elems!(gjs)
            JACC.Multi.copy!(js, gjs) #js = gjs
            alpha0 = JACC.Multi.parallel_reduce(SIZE, dot, jr, jr)
            alpha1 = JACC.Multi.parallel_reduce(SIZE, dot, jp, js)
            alpha = FloatType(alpha0 / alpha1)
            m_alpha = FloatType(alpha * FloatType(-1.0))
            JACC.Multi.parallel_for(SIZE, axpy, m_alpha, jr, js)
            JACC.Multi.parallel_for(SIZE, axpy, alpha, jx, jp)
            beta0 = JACC.Multi.parallel_reduce(SIZE, dot, jr, jr)
            beta1 = JACC.Multi.parallel_reduce(SIZE, dot, jr_old, jr_old)
            beta = FloatType(beta0 / beta1)
            JACC.Multi.copy!(jr_aux, jr)
            JACC.Multi.parallel_for(SIZE, axpy, beta, jr_aux, jp)
            ccond = JACC.Multi.parallel_reduce(SIZE, dot, jr, jr)
            cond = ccond
            JACC.Multi.copy!(jp, jr_aux)
            JACC.Multi.copy!(gjp, jp) #gjp = jp
            JACC.Multi.sync_ghost_elems!(gjp)
        end
        @test cond <= 1e-14
    end
else
    @skipped_testset "Multi" "see JACC.jl#381"
end

if JACC.backend != "metal" && JACC.backend != "amdgpu"
    @testset "CG Async" begin
        function matvecmul(i, a1, a2, a3, x, y, SIZE)
            if i == 1
                y[i] = a2[i] * x[i] + a1[i] * x[i + 1]
            elseif i == SIZE
                y[i] = a3[i] * x[i - 1] + a2[i] * x[i]
            elseif i > 1 && i < SIZE
                y[i] = a3[i] * x[i - 1] + a2[i] * +x[i] + a1[i] * +x[i + 1]
            end
        end

        SIZE = 10
        a0 = JACC.Async.ones(1, SIZE)
        a1 = JACC.Async.fill(1, FloatType(4.0), SIZE)
        a2 = JACC.Async.ones(1, SIZE)
        r = JACC.Async.fill(2, FloatType(0.5), SIZE)
        p = JACC.Async.fill(1, FloatType(0.5), SIZE)
        s1 = JACC.Async.zeros(1, SIZE)
        s2 = JACC.Async.zeros(2, SIZE)
        x = JACC.Async.zeros(1, SIZE)
        r_old = JACC.Async.zeros(1, SIZE)
        r_aux = JACC.Async.zeros(1, SIZE)

        cond = 1.0

        while cond[1, 1] >= 1e-14
            copyto!(r_old, r)

            JACC.Async.parallel_for(1, SIZE, matvecmul, a0, a1, a2, p, s1, SIZE)

            alpha1 = JACC.Async.parallel_reduce(1, SIZE, dot, p, s1)
            alpha0 = JACC.Async.parallel_reduce(2, SIZE, dot, r, r)
            JACC.Async.synchronize()

            alpha = JACC.to_host(alpha0)[] / JACC.to_host(alpha1)[]
            negative_alpha = alpha * -1.0

            copyto!(s2, s1)
            JACC.Async.parallel_for(1, SIZE, axpy, alpha, x, p)
            JACC.Async.parallel_for(2, SIZE, axpy, negative_alpha, r, s2)
            JACC.Async.synchronize()

            beta1 = JACC.Async.parallel_reduce(1, SIZE, dot, r_old, r_old)
            beta0 = JACC.Async.parallel_reduce(2, SIZE, dot, r, r)
            JACC.Async.synchronize()
            beta = JACC.to_host(beta0)[] / JACC.to_host(beta1)[]

            copyto!(r_aux, r)

            JACC.Async.parallel_for(1, SIZE, axpy, beta, r_aux, p)
            ccond = JACC.Async.parallel_reduce(2, SIZE, dot, r, r)
            JACC.Async.synchronize()
            cond = JACC.to_host(ccond)[]

            copyto!(p, r_aux)
        end
        @test cond[1, 1] <= 1e-14
    end
else
    @skipped_testset "CG Async" "see JACC.jl#381"
end

if JACC.backend != "metal"
    @testset "parallel_reduce array async" begin
        ha = FloatType[3, -7, 11, 2, 5, -1, 8, 0, 4, 9]
        hm = reshape(FloatType.(1:12) .- FloatType(5), 3, 4)
        for id in (1, 2)
            a = JACC.Async.array(id, ha)
            m = JACC.Async.array(id, hm)
            rsum = JACC.Async.parallel_reduce(id, a)
            radd = JACC.Async.parallel_reduce(id, +, a)
            rmax = JACC.Async.parallel_reduce(id, max, a)
            rmin = JACC.Async.parallel_reduce(id, min, a)
            rinit = JACC.Async.parallel_reduce(id, max, a; init = FloatType(100))
            mmax = JACC.Async.parallel_reduce(id, max, m)
            mmin = JACC.Async.parallel_reduce(id, min, m)
            msum = JACC.Async.parallel_reduce(id, m)
            JACC.Async.synchronize()
            @test JACC.to_host(rsum)[] ≈ sum(ha)
            @test JACC.to_host(radd)[] ≈ sum(ha)
            @test JACC.to_host(rmax)[] == maximum(ha)
            @test JACC.to_host(rmin)[] == minimum(ha)
            @test JACC.to_host(rinit)[] == FloatType(100)
            @test JACC.to_host(mmax)[] == maximum(hm)
            @test JACC.to_host(mmin)[] == minimum(hm)
            @test JACC.to_host(msum)[] ≈ sum(hm)
        end
    end
else
    @skipped_testset "parallel_reduce array async" "no Async on Metal"
end

if JACC.backend != "oneapi"
    @testset "rand-Float32" begin
        N = 1_000
        x = JACC.zeros(Float32, N)

        function rand_kernel(i, x)
            @inbounds x[i] = rand(Float32) * 2 - 1
        end

        JACC.@parallel_for range=N rand_kernel(x)
        x_host = JACC.to_host(x)
        @test all(-1 .<= x_host .<= 1)

        JACC.parallel_for(N, x) do i, x
            @inbounds x[i] = rand(Float32)
        end
        x_host = JACC.to_host(x)
        @test all(0 .<= x_host .<= 1)
    end
else
    @skipped_testset "rand-Float32" "no custom RNG"
end

if JACC.backend != "metal" && JACC.backend != "oneapi"
    @testset "rand-Float64" begin
        N = 1_000
        x = JACC.zeros(Float64, N)

        function rand_kernel(i, x)
            @inbounds x[i] = rand(Float64) * 2 - 1
        end

        JACC.@parallel_for range=N rand_kernel(x)
        x_host = JACC.to_host(x)
        @test all(-1 .<= x_host .<= 1)

        JACC.parallel_for(N, x) do i, x
            @inbounds x[i] = rand(Float64)
        end
        x_host = JACC.to_host(x)
        @test all(0 .<= x_host .<= 1)
    end
elseif JACC.backend == "metal"
    @skipped_testset "rand-Float64" "no Float64 on Metal"
else
    @skipped_testset "rand-Float64" "no custom RNG"
end

# Regression tests for 2D `parallel_for`/`parallel_reduce` on NON-SQUARE arrays.
#
# On GPU backends, 2D kernels map one array dimension to the grid x-axis and the
# other to the y-axis. When `M < N`, the axes are swapped so the larger extent
# lands on the x-axis (whose grid-dimension limit is far larger than the y-axis).
# All existing 2D tests use square `(N, N)` matrices, which never exercise that
# swap, so bugs in the swapped index mapping / launch configuration are invisible.
# These cases use both wide (`M < N`) and tall (`M > N`) shapes across a range of
# aspect ratios and verify that every cell is covered exactly.
@testset "parallel_for non-square 2D" begin
    nonsquare_dims = [(2, 5), (5, 2), (7, 13), (13, 7),
        (3, 257), (257, 3), (128, 1024), (1024, 128)]
    write2d(i, j, A) = (@inbounds A[i, j] = (j - 1) * size(A, 1) + i; nothing)
    for (M, N) in nonsquare_dims
        exp = FloatType[(j - 1) * M + i for i in 1:M, j in 1:N]

        # auto-configured launch
        A = JACC.zeros(FloatType, M, N)
        JACC.parallel_for((M, N), write2d, A)
        @test JACC.to_host(A) == exp

        # explicit thread block: the swap (when needed) must still cover every cell
        B = JACC.zeros(FloatType, M, N)
        JACC.parallel_for(JACC.launch_spec(; threads = (16, 16)), (M, N), write2d, B)
        @test JACC.to_host(B) == exp
    end
end

# Regression test for #476: N is large enough that cld(N, 32) exceeds the
# y-grid limit (65535 on CUDA, 65536 on AMDGPU), forcing the swapped-axes
# fallback to be taken.
@testset "parallel_for 2D swapped-axes fallback" begin
    fill2d!(i, j, x) = (@inbounds x[i, j] = 1; nothing)
    M, N = 32, 2^22
    x = JACC.zeros(Int8, M, N)
    JACC.parallel_for((M, N), fill2d!, x)
    @test all(==(1), JACC.to_host(x))
end

@testset "parallel_reduce non-square 2D" begin
    nonsquare_dims = [(2, 5), (5, 2), (7, 13), (13, 7),
        (3, 257), (257, 3), (128, 1024), (1024, 128)]
    elem2d(i, j, A) = (@inbounds A[i, j])
    for (M, N) in nonsquare_dims
        A = JACC.ones(FloatType, M, N)
        s = JACC.parallel_reduce((M, N), elem2d, A; op = +, init = zero(FloatType))
        @test s == FloatType(M * N)
    end
end
