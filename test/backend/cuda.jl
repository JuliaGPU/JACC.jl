import CUDA

@testset "TestBackend" begin
    @test JACC.backend == "cuda"
    @test JACC.default_backend() == JACC.get_backend(JACC.Backend.cuda)
end

@testset "array_types" begin
    using CUDA
    import CUDA: CuArray, DeviceMemory
    N = 10

    # zeros
    x = JACC.zeros(Float64, N)
    @test typeof(x) == CuArray{Float64, 1, DeviceMemory}
    @test eltype(x) == Float64
    y = JACC.zeros(Int32, N)
    @test typeof(y) == CuArray{Int32, 1, DeviceMemory}
    @test eltype(y) == Int32

    # ones
    x = JACC.ones(Float64, N)
    @test typeof(x) == CuArray{Float64, 1, DeviceMemory}
    @test eltype(x) == Float64
    y = JACC.ones(Int32, N)
    @test typeof(y) == CuArray{Int32, 1, DeviceMemory}
    @test eltype(y) == Int32

    # fill
    x = JACC.fill(10.0, N)
    @test typeof(x) == CuArray{Float64, 1, DeviceMemory}
    y = JACC.fill(10, (N,))
    @test typeof(y) == CuArray{Int, 1, DeviceMemory}
    x2 = JACC.fill(10.0, N, N)
    @test typeof(x2) == CuArray{Float64, 2, DeviceMemory}
    y2 = JACC.fill(10, (N, N))
    @test typeof(y2) == CuArray{Int, 2, DeviceMemory}
    x3 = JACC.fill(10.0, N, N, N)
    @test typeof(x3) == CuArray{Float64, 3, DeviceMemory}
    y3 = JACC.fill(10, (N, N, N))
    @test typeof(y3) == CuArray{Int, 3, DeviceMemory}

    # array
    x = JACC.array(N)
    @test typeof(x) == CuVector{Float64, DeviceMemory}
    x = JACC.array(Float32, N)
    @test typeof(x) == CuVector{Float32, DeviceMemory}
    a = JACC.array(5, 4)
    b = JACC.array((5, 4))
    @test typeof(a) == CuMatrix{Float64, DeviceMemory}
    @test typeof(b) == CuMatrix{Float64, DeviceMemory}
    x = JACC.array(; type = Int, dims = 10)
    @test typeof(x) == CuVector{Int, DeviceMemory}
    x = JACC.array(; type = Complex{Float32}, dims = (5, 5, 5))
    @test typeof(x) == CuArray{Complex{Float32}, 3, DeviceMemory}
end

@testset "reduce_block_sizes" begin
    # The block and grid reduction kernels launched directly, at block sizes
    # that are and are not powers of two. parallel_reduce takes its block size
    # from the kernel's launch configuration, which need not be a power of
    # two, and the tree inside a block has to count every entry either way.
    ext = Base.get_extension(JACC, :CUDAExt)
    block_reduce = ext._parallel_reduce_cuda
    grid_reduce = ext._reduce_kernel_cuda
    one_per_item(i) = 1
    for threads in (1, 2, 3, 96, 100, 256, 384, 500, 512)
        N = 3 * threads + 1
        blocks = cld(N, threads)
        shmem = threads * sizeof(Int)
        tmp = CUDA.zeros(Int, blocks)
        ret = CUDA.zeros(Int, 1)
        CUDA.@cuda threads=threads blocks=blocks shmem=shmem block_reduce(
            N, +, tmp, 0, one_per_item)
        CUDA.@cuda threads=threads blocks=1 shmem=shmem grid_reduce(
            blocks, +, tmp, 0, ret)
        @test Base.Array(ret)[1] == N
    end
end

@testset "stream" begin
    using CUDA
    sd1 = JACC.default_stream()
    @test typeof(sd1) == CuStream
    sd2 = JACC.default_stream()
    @test sd2 === sd1
    s1 = JACC.create_stream()
    @test typeof(s1) == CuStream
    @test s1 != sd1
    s2 = JACC.create_stream()
    @test s2 != s1
end

@testset "launch bound" begin
    # The bound is the kernel's .maxntid; the block chosen stays within it.
    a = JACC.zeros(Float64, 1000)
    spec = JACC.launch_spec(; maxthreads = 64)
    JACC.parallel_for(spec, 1000, a) do i, a
        @inbounds a[i] = i
    end
    @test Array(a) == 1.0:1000.0
    sizes = JACC.zeros(Int, 1000)
    JACC.parallel_for(spec, 1000, sizes) do i, sizes
        @inbounds sizes[i] = CUDA.blockDim().x
    end
    @test all(x -> 1 <= x <= 64, Array(sizes))
    spec = JACC.launch_spec(; maxthreads = 64)
    sizes = JACC.zeros(Int, 100, 100)
    JACC.parallel_for(spec, (100, 100), sizes) do i, j, sizes
        dims = CUDA.blockDim()
        @inbounds sizes[i, j] = dims.x * dims.y
    end
    @test all(x -> 1 <= x <= 64, Array(sizes))
    spec = JACC.launch_spec(; maxthreads = 64)
    sizes = JACC.zeros(Int, 20, 20, 20)
    JACC.parallel_for(spec, (20, 20, 20), sizes) do i, j, k, sizes
        dims = CUDA.blockDim()
        @inbounds sizes[i, j, k] = dims.x * dims.y * dims.z
    end
    @test all(x -> 1 <= x <= 64, Array(sizes))
    spec = JACC.launch_spec(; maxthreads = 64, threads = 128)
    @test_throws ArgumentError JACC.parallel_for(
        spec, 1000, (i, a) -> nothing, a)
end

include("preferences.jl")

@testset "preferences" begin
    test_preferences(:CUDA)
end
