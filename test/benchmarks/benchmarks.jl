using JACC
using BenchmarkTools
using Statistics
using Base: Callable

function print_header(name::AbstractString, SIZE)
    printstyled("\n", name, "\n"; bold = true, underline = true)
    @show SIZE
end

function run_benchmark_elapsed(f::Callable, x...)
    durs = zeros(Float64, 10)
    for n in 1:10
        durs[n] = @elapsed f(x...)
    end
    println("First run: ", durs[1])
    println("Mean:      ", mean(durs))
    println("Mean (-1): ", mean(durs[2:10]))
end

function run_benchmark_bench(f::Callable, x...)
    b = @benchmark $(f)($x...)
    io = IOContext(stdout)
    show(io, MIME("text/plain"), b)
    println()
end

function run_benchmark_set(set, x...)
    conf = JACCBench.getconf()
    if conf.warmup
        for bf in set
            bf(x...)
        end
    end
    for bf in set
        printstyled("\nBenchmarking ", bf, "\n"; bold = true)
        if conf.method === Method.time
            run_benchmark_elapsed(bf, x...)
        elseif conf.method === Method.bench
            run_benchmark_bench(bf, x...)
        end
    end
end

function axpy_jacc(SIZE::JACC.IDims, alpha, x, y)
    JACC.parallel_for(SIZE, axpy, alpha, x, y)
end

push!(JACCBench.axpy_comps, axpy_jacc)

function axpy_benchmark(name::AbstractString, SIZE)
    print_header(name, SIZE)
    x = round.(rand(Float32, SIZE) * 100)
    y = round.(rand(Float32, SIZE) * 100)
    alpha = 2.5
    dx = JACC.array(copy(x)) # the threads backend would alias x itself
    dy = JACC.array(y)
    for bf in JACCBench.axpy_comps
        copyto!(dx, x)
        bf(SIZE, alpha, dx, dy)
        @test Array(dx) ≈ x .+ alpha .* y
    end
    run_benchmark_set(JACCBench.axpy_comps, SIZE, alpha, dx, dy)
end

@testset "AXPY_1D" begin
    SIZE = JACCBench.getconf().size_1d
    axpy_benchmark("AXPY 1D", SIZE)
end

@testset "AXPY_2D" begin
    SIZE = JACCBench.getconf().size_2d
    axpy_benchmark("AXPY 2D", SIZE)
end

function dot_jacc(SIZE::JACC.IDims, x, y)
    JACC.parallel_reduce(SIZE, dot, x, y)
end

push!(JACCBench.dot_comps, dot_jacc)

function dot_benchmark(name::AbstractString, SIZE)
    print_header(name, SIZE)
    x = JACC.ones(SIZE)
    y = JACC.ones(SIZE)
    for bf in JACCBench.dot_comps
        @test bf(SIZE, x, y) ≈ prod(SIZE)
    end
    run_benchmark_set(JACCBench.dot_comps, SIZE, x, y)
end

@testset "DOT_1D" begin
    SIZE = JACCBench.getconf().size_1d
    dot_benchmark("DOT 1D", SIZE)
end

@testset "DOT_2D" begin
    SIZE = JACCBench.getconf().size_2d
    dot_benchmark("DOT 2D", SIZE)
end

sum_elem(i, x) = @inbounds x[i]

function sum_jacc(SIZE::Integer, x)
    JACC.parallel_reduce(SIZE, sum_elem, x)
end

push!(JACCBench.sum_comps, sum_jacc)

@testset "SUM_1D" begin
    SIZE = JACCBench.getconf().size_1d
    print_header("SUM 1D", SIZE)
    x = JACC.ones(SIZE)
    for bf in JACCBench.sum_comps
        @test bf(SIZE, x) ≈ SIZE
    end
    run_benchmark_set(JACCBench.sum_comps, SIZE, x)
end

launch_body(i, x...) = nothing

const LAUNCH_N = 64
const LAUNCHES = 100

function launch_loop(launch::L, sync::S) where {L, S}
    function loop()
        for _ in 1:LAUNCHES
            launch()
        end
        sync()
    end
end

function launch_set(name, launch, sync)
    printstyled("\nBenchmarking ", name, ", async\n"; bold = true)
    run_benchmark_bench(launch_loop(launch, sync))
    printstyled("\nBenchmarking ", name, ", sync\n"; bold = true)
    run_benchmark_bench(launch_loop(() -> (launch(); sync()), sync))
end

function latency_benchmark(nargs, args)
    print_header("LAUNCH $nargs arguments, $LAUNCHES launches per sample",
        LAUNCH_N)
    launch_set("JACC",
        () -> JACC.parallel_for(;
            range = LAUNCH_N, f = launch_body, args = args, sync = false),
        JACC.synchronize)
    launch_set("native", () -> launch_native(args...), synchronize_native)
end

@testset "LAUNCH" begin
    # arrays and scalars in turn; the scalars alternate Int32 and Float32
    arg(k) = isodd(k) ? JACC.array(zeros(Float32, 4)) :
             k % 4 == 2 ? Int32(k) : Float32(k)
    for nargs in (0, 5, 10, 15, 20)
        latency_benchmark(nargs, ntuple(arg, nargs))
    end
end
