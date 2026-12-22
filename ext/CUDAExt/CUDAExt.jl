module CUDAExt

using JACC, CUDA

const CUDATag = Type{CUDABackend}
JACC.get_backend(::Val{:cuda}) = CUDABackend()
JACC.get_backend_type(::Val{:cuda}) = CUDABackend

# overloaded array functions
include("array.jl")
include("multi.jl")
include("async.jl")

default_stream() = CUDA.stream()

JACC.default_stream(::CUDATag) = default_stream()

JACC.create_stream(::CUDATag) = CUDA.CuStream()

function JACC.synchronize(::CUDATag; stream = default_stream())
    CUDA.synchronize(stream)
end

@inline function _max_shmem_size(kernel)
    maxShmem = attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
    shmemUsedByKernel = CUDA.memory(kernel).shared
    return maxShmem - shmemUsedByKernel
end

@inline _kernel_args(args...) = cudaconvert.((args))

@inline function _make_kernel(kernel_function, kargs, ::Nothing)
    p_tt = Tuple{Core.Typeof.(kargs)...}
    return cufunction(kernel_function, p_tt)
end

@inline function _make_kernel(kernel_function, kargs, kname::AbstractString)
    if isdigit(first(kname))
        kname = "k_" * kname
    end
    p_tt = Tuple{Core.Typeof.(kargs)...}
    return cufunction(kernel_function, p_tt; name = kname)
end

@inline function _make_kernel(kernel_function, kargs, kname, maxthreads::Int)
    maxthreads > 0 || return _make_kernel(kernel_function, kargs, kname)
    p_tt = Tuple{Core.Typeof.(kargs)...}
    kname === nothing && return cufunction(kernel_function, p_tt; maxthreads)
    if isdigit(first(kname))
        kname = "k_" * kname
    end
    return cufunction(kernel_function, p_tt; name = kname, maxthreads)
end

@inline function _kernel_maxshmem(kernel_function, kargs, kname)
    p_kernel = _make_kernel(kernel_function, kargs, kname)
    return (p_kernel, _max_shmem_size(p_kernel))
end

# The kernel compiled under the launch bound of `spec`, when it sets one.
@inline function _kernel_maxshmem(kernel_function, kargs, kname,
        spec::LaunchSpec{CUDABackend})
    p_kernel = _make_kernel(kernel_function, kargs, kname, spec.maxthreads)
    return (p_kernel, _max_shmem_size(p_kernel))
end

# The block size the occupancy query suggests, kept within the launch bound.
@inline function _bounded_threads(kernel, spec::LaunchSpec{CUDABackend})
    threads = CUDA.launch_configuration(
        kernel.fun; shmem = spec.shmem_size).threads
    return spec.maxthreads > 0 ? min(threads, spec.maxthreads) : threads
end

@inline function _check_bound(spec::LaunchSpec{CUDABackend})
    if spec.maxthreads > 0 && prod(spec.threads) > spec.maxthreads
        throw(ArgumentError("LaunchSpec: threads = $(spec.threads) exceed " *
                            "maxthreads = $(spec.maxthreads)"))
    end
    return nothing
end

@inline function _kernel_maxthreads(kernel_function, kargs, kname)
    p_kernel = _make_kernel(kernel_function, kargs, kname)
    return (p_kernel, CUDA.launch_configuration(p_kernel.fun).threads)
end

function JACC.parallel_for(f::F, ::CUDATag, N::Integer, x::Vararg{Any, NV};
        name = nothing) where {F, NV}
    N > 0 || return nothing
    kargs = _kernel_args(N, f, x...)
    kernel, shmem_size = _kernel_maxshmem(_parallel_for_cuda, kargs, name)
    config = CUDA.launch_configuration(kernel.fun; shmem = shmem_size)
    threads = min(N, config.threads)
    blocks = cld(N, threads)
    kernel(kargs...; threads = threads, blocks = blocks, shmem = shmem_size)
    CUDA.synchronize()
end

function JACC.parallel_for(
        f::F, spec::LaunchSpec{CUDABackend}, N::Integer, x::Vararg{Any, NV};
        name = nothing) where {F, NV}
    N > 0 || return nothing
    kargs = _kernel_args(N, f, x...)
    kernel, shmem_size = _kernel_maxshmem(_parallel_for_cuda, kargs, name, spec)
    if spec.shmem_size < 0
        spec.shmem_size = shmem_size
    end
    if spec.threads == 0
        spec.threads = min(N, _bounded_threads(kernel, spec))
    end
    _check_bound(spec)
    if spec.blocks == 0
        spec.blocks = cld(N, spec.threads)
    end
    kernel(kargs...; threads = spec.threads, blocks = spec.blocks,
        shmem = spec.shmem_size, stream = spec.stream)
    if spec.sync
        CUDA.synchronize(spec.stream)
    end
end

abstract type BlockIndexer2D end

struct BlockIndexerBasic <: BlockIndexer2D end

# COV_EXCL_START
@inline function (blkIter::BlockIndexerBasic)()
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    return (i, j)
end
# COV_EXCL_STOP

struct BlockIndexerSwapped <: BlockIndexer2D end

# COV_EXCL_START
@inline function (blkIter::BlockIndexerSwapped)()
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    return (i, j)
end
# COV_EXCL_STOP

# Coalescing-aware 2D block shape for a column-major (m rows x n cols) launch.
# Consecutive threads (threadIdx().x, the warp direction) must walk the stride-1
# (row) dimension for global-memory access to coalesce. The aspect-ratio
# heuristic gives good shapes for square/tall arrays, but starves x (down to 1
# thread) for wide arrays — so we floor x at a full warp whenever there are
# enough rows, and otherwise use every available row.
@inline function _block_shape_2d(maxthreads, m, n)
    maxThreadsX = sqrt(maxthreads)
    y_thr = clamp(floor(Int, (n / m) * maxThreadsX), 1, maxthreads)
    x_thr = fld(maxthreads, y_thr)
    if x_thr < 32 && m >= 32
        x_thr = 32
        y_thr = fld(maxthreads, x_thr)
    elseif m < 32 && x_thr < m
        x_thr = m
        y_thr = max(1, fld(maxthreads, x_thr))
    end
    return (x_thr, y_thr)
end

# Generic launcher used for the swapped-axes fallback (uncoalesced, last resort).
function _parallel_for(
        indexer::TI, f::F, (m, n), (M, N), x::Vararg{Any, NV};
        name = nothing) where {TI, F, NV}
    kargs = _kernel_args(indexer, (M, N), f, x...)
    kernel, shmem_size = _kernel_maxshmem(_parallel_for_cuda_MN, kargs, name)
    config = CUDA.launch_configuration(kernel.fun; shmem = shmem_size)
    maxThreadsX = sqrt(config.threads)
    y_thr = clamp(floor(Int, (n / m) * maxThreadsX), 1, config.threads)
    x_thr = fld(config.threads, y_thr)
    threads = (x_thr, y_thr)
    blocks = (cld(m, x_thr), cld(n, y_thr))
    kernel(kargs...; threads = threads, blocks = blocks, shmem = shmem_size)
    CUDA.synchronize()
end

function JACC.parallel_for(
        f::F, ::CUDATag, (M, N)::NTuple{2, Integer},
        x::Vararg{Any, NV}; name = nothing) where {F, NV}
    (M > 0 && N > 0) || return nothing
    dev = CUDA.device()
    maxBlocks = (
        x = attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_GRID_DIM_X),
        y = attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)
    )
    # Prefer the coalesced (basic) mapping and only swap axes when it is
    # *necessary* — i.e. when the basic grid would exceed the y-dimension limit.
    # Swapping moves the large extent onto the x-axis (which has a far larger
    # limit) but sacrifices memory coalescing, so it must be a last resort.
    kargs = _kernel_args(BlockIndexerBasic(), (M, N), f, x...)
    kernel, shmem_size = _kernel_maxshmem(_parallel_for_cuda_MN, kargs, name)
    config = CUDA.launch_configuration(kernel.fun; shmem = shmem_size)
    x_thr, y_thr = _block_shape_2d(config.threads, M, N)
    if cld(N, y_thr) > maxBlocks.y && maxBlocks.x >= maxBlocks.y
        _parallel_for(
            BlockIndexerSwapped(), f, (N, M), (M, N), x...; name = name)
    else
        blocks = (cld(M, x_thr), cld(N, y_thr))
        kernel(kargs...; threads = (x_thr, y_thr), blocks = blocks,
            shmem = shmem_size)
        CUDA.synchronize()
    end
end

function _parallel_for(
        indexer::TI, f::F, spec::LaunchSpec{CUDABackend}, (m, n),
        (M, N), x::Vararg{Any, NV}; name = nothing) where {TI, F, NV}
    kargs = _kernel_args(indexer, (M, N), f, x...)
    kernel, shmem_size = _kernel_maxshmem(
        _parallel_for_cuda_MN, kargs, name, spec)

    if spec.shmem_size < 0
        spec.shmem_size = shmem_size
    end

    if spec.threads == 0
        threads = _bounded_threads(kernel, spec)
        maxThreadsX = sqrt(threads)
        y_thr = clamp(floor(Int, (n / m) * maxThreadsX), 1, threads)
        x_thr = fld(threads, y_thr)
        spec.threads = (x_thr, y_thr)
    end
    _check_bound(spec)

    if spec.blocks == 0
        spec.blocks = (cld(m, spec.threads[1]), cld(n, spec.threads[2]))
    end

    kernel(kargs...; threads = spec.threads, blocks = spec.blocks,
        shmem = spec.shmem_size, stream = spec.stream)
    if spec.sync
        CUDA.synchronize(spec.stream)
    end
end

function JACC.parallel_for(
        f::F, spec::LaunchSpec{CUDABackend},
        (M, N)::NTuple{2, Integer}, x::Vararg{Any, NV}; name = nothing) where {
        F, NV}
    (M > 0 && N > 0) || return nothing
    dev = CUDA.device()
    maxBlocks = (
        x = attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_GRID_DIM_X),
        y = attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)
    )
    # Determine the y-threads the basic launch would use (from the user's block
    # if given, otherwise the coalescing-aware default), then swap axes only if
    # the basic grid would overflow the y-dimension limit.
    if spec.threads == 0
        kargs = _kernel_args(BlockIndexerBasic(), (M, N), f, x...)
        (kernel,
            shmem_size) = _kernel_maxshmem(
            _parallel_for_cuda_MN, kargs, name, spec)
        if spec.shmem_size < 0
            spec.shmem_size = shmem_size
        end
        x_thr, y_thr = _block_shape_2d(_bounded_threads(kernel, spec), M, N)
        if cld(N, y_thr) > maxBlocks.y && maxBlocks.x >= maxBlocks.y
            _parallel_for(BlockIndexerSwapped(), f, spec, (N, M), (M, N), x...)
        else
            spec.threads = (x_thr, y_thr)
            if spec.blocks == 0
                spec.blocks = (cld(M, x_thr), cld(N, y_thr))
            end
            kernel(kargs...; threads = spec.threads, blocks = spec.blocks,
                shmem = spec.shmem_size, stream = spec.stream)
            if spec.sync
                CUDA.synchronize(spec.stream)
            end
        end
    else
        y_thr = spec.threads[2]
        if cld(N, y_thr) > maxBlocks.y && maxBlocks.x >= maxBlocks.y
            _parallel_for(BlockIndexerSwapped(), f, spec,
                (N, M), (M, N), x...; name = name)
        else
            _parallel_for(
                BlockIndexerBasic(), f, spec, (M, N), (M, N), x...; name = name)
        end
    end
end

function JACC.parallel_for(
        f::F, ::CUDATag, (L, M, N)::NTuple{3, Integer},
        x::Vararg{Any, NV}; name = nothing) where {F, NV}
    (L > 0 && M > 0 && N > 0) || return nothing
    kargs = _kernel_args((L, M, N), f, x...)
    kernel, shmem_size = _kernel_maxshmem(_parallel_for_cuda_LMN, kargs, name)
    numThreads = 32
    Lthreads = min(L, numThreads)
    Mthreads = min(M, numThreads)
    Nthreads = 1
    Lblocks = cld(L, Lthreads)
    Mblocks = cld(M, Mthreads)
    Nblocks = cld(N, Nthreads)
    kernel(kargs...; threads = (Lthreads, Mthreads, Nthreads),
        blocks = (Lblocks, Mblocks, Nblocks), shmem = shmem_size)
    CUDA.synchronize()
end

function JACC.parallel_for(
        f::F, spec::LaunchSpec{CUDABackend},
        (L, M, N)::NTuple{3, Integer}, x::Vararg{Any, NV};
        name = nothing) where {F, NV}
    (L > 0 && M > 0 && N > 0) || return nothing
    kargs = _kernel_args((L, M, N), f, x...)
    kernel, shmem_size = _kernel_maxshmem(
        _parallel_for_cuda_LMN, kargs, name, spec)
    if spec.shmem_size < 0
        spec.shmem_size = shmem_size
    end
    if spec.threads == 0
        numThreads = spec.maxthreads > 0 ?
                     max(1, isqrt(min(spec.maxthreads, 1024))) : 32
        Lthreads = min(L, numThreads)
        Mthreads = min(M, numThreads)
        Nthreads = 1
        spec.threads = (Lthreads, Mthreads, Nthreads)
    end
    _check_bound(spec)
    if spec.blocks == 0
        Lblocks = cld(L, spec.threads[1])
        Mblocks = cld(M, spec.threads[2])
        Nblocks = cld(N, spec.threads[3])
        spec.blocks = (Lblocks, Mblocks, Nblocks)
    end
    kernel(kargs...; threads = spec.threads, blocks = spec.blocks,
        shmem = spec.shmem_size, stream = spec.stream)
    if spec.sync
        CUDA.synchronize(spec.stream)
    end
end

mutable struct CUDAReduceWorkspace{T, TP <: JACC.WkProp} <: JACC.ReduceWorkspace
    tmp::CUDA.CuArray{T}
    ret::CUDA.CuArray{T}
end

function JACC.reduce_workspace(::CUDATag, init::T) where {T}
    CUDAReduceWorkspace{T, JACC.Managed}(
        CUDA.CuArray{T}(undef, 0), CUDA.CuArray{T}(undef, 1))
end

function JACC.reduce_workspace(::CUDATag, tmp::CUDA.CuArray{T},
        init::CUDA.CuArray{T}) where {T}
    CUDAReduceWorkspace{T, JACC.Unmanaged}(tmp, init)
end

# Ensure the partial-results buffer is sized for this launch. Every block
# writes its slot before the last kernel reads it, so no `fill!` is needed
# here — the reduce is a pure sequence of async kernel launches on the stream.
@inline function _init!(
        wk::CUDAReduceWorkspace{T, JACC.Managed}, blocks, init) where {T}
    if length(wk.tmp) != prod(blocks)
        wk.tmp = CUDA.CuArray{typeof(init)}(undef, blocks)
    end
    return nothing
end

@inline function _init!(
        wk::CUDAReduceWorkspace{T, JACC.Unmanaged}, blocks, init) where {T}
    nothing
end

JACC.get_result(wk::CUDAReduceWorkspace) = Base.Array(wk.ret)[]

_make_kname(base::AbstractString, sfx::AbstractString) = base * "__" * sfx
_make_kname(::Nothing, ::AbstractString) = nothing

function JACC._parallel_reduce!(reducer::JACC.ParallelReduce{CUDABackend},
        N::Integer, f::F, x::Vararg{Any, NV}; name = nothing) where {F, NV}
    wk = reducer.workspace
    op = reducer.op
    init = reducer.init

    kargs1 = _kernel_args(N, op, wk.ret, f, x...)
    kernel1,
    maxThreads_1 = _kernel_maxthreads(_parallel_reduce_cuda, kargs1,
        _make_kname(name, "block_reduce"))

    kargs2 = _kernel_args(1, op, wk.ret, init, wk.ret)
    kernel2,
    maxThreads_2 = _kernel_maxthreads(_reduce_kernel_cuda, kargs2,
        _make_kname(name, "grid_reduce"))

    threads = min(maxThreads_1, maxThreads_2, 512)
    shmem_size = threads * sizeof(init)
    # Launch enough blocks to fill all SMs once. If N is small, launch no more
    # threads than the number of elements, but at least one block.
    blocks = max(1, min(cld(N, threads),
        CUDA.active_blocks(kernel1.fun, threads; shmem = shmem_size) *
        attribute(device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)))

    _init!(wk, blocks, init)

    kargs = _kernel_args(N, op, wk.tmp, f, x...)
    kernel1(kargs...; threads = threads, blocks = blocks,
        shmem = shmem_size, stream = reducer.stream)

    kargs = _kernel_args(blocks, op, wk.tmp, init, wk.ret)
    kernel2(kargs...; threads = threads, blocks = 1,
        shmem = shmem_size, stream = reducer.stream)

    if reducer.sync
        CUDA.synchronize(reducer.stream)
    end

    return nothing
end

function JACC.parallel_reduce(
        f::F, ::CUDATag, N::Integer, x::Vararg{Any, NV}; op::OP, init,
        name = nothing) where {F, NV, OP}
    reducer = JACC.ParallelReduce{CUDABackend, typeof(init), typeof(op),
        typeof(N), CUDAReduceWorkspace{typeof(init), JACC.Managed}}(;
        range = N, op = op, init = init)
    JACC._parallel_reduce!(reducer, N, f, x...; name = name)
    return JACC.get_result(reducer)
end

function JACC._parallel_reduce!(reducer::JACC.ParallelReduce{CUDABackend},
        (M, N)::NTuple{2, Integer}, f::F, x::Vararg{Any, NV}; name = nothing) where {
        F, NV}
    init = reducer.init
    op = reducer.op
    numThreads = 16
    Mthreads = numThreads
    Nthreads = numThreads
    threads = (Mthreads, Nthreads)
    Mblocks = cld(M, threads[1])
    Nblocks = cld(N, threads[2])
    blocks = (Mblocks, Nblocks)
    shmem_size = 16 * 16 * sizeof(init)

    wk = reducer.workspace
    _init!(wk, blocks, init)

    kargs1 = _kernel_args((M, N), op, wk.tmp, f, x...)
    kernel1 = _make_kernel(_parallel_reduce_cuda_MN, kargs1,
        _make_kname(name, "block_reduce"))
    kernel1(kargs1...; threads = threads, blocks = blocks, shmem = shmem_size,
        stream = reducer.stream)

    kargs2 = _kernel_args(blocks, op, wk.tmp, init, wk.ret)
    kernel2 = _make_kernel(_reduce_kernel_cuda_MN, kargs2,
        _make_kname(name, "grid_reduce"))
    kernel2(kargs2...; threads = threads, blocks = (1, 1), shmem = shmem_size,
        stream = reducer.stream)

    if reducer.sync
        CUDA.synchronize(reducer.stream)
    end

    return nothing
end

function JACC.parallel_reduce(
        f::F, ::CUDATag, (M, N)::NTuple{2, Integer},
        x::Vararg{Any, NV}; op::OP, init, name = nothing) where {F, NV, OP}
    numThreads = 16
    Mthreads = numThreads
    Nthreads = numThreads
    threads = (Mthreads, Nthreads)
    Mblocks = cld(M, Mthreads)
    Nblocks = cld(N, Nthreads)
    blocks = (Mblocks, Nblocks)
    shmem_size = 16 * 16 * sizeof(init)
    # no fill! needed, every block writes its slot
    ret = CUDA.CuArray{typeof(init)}(undef, (Mblocks, Nblocks))
    rret = CUDA.CuArray([init])

    kargs1 = _kernel_args((M, N), op, ret, f, x...)
    kernel1 = _make_kernel(_parallel_reduce_cuda_MN, kargs1,
        _make_kname(name, "block_reduce"))
    kernel1(kargs1...; threads = threads, blocks = blocks, shmem = shmem_size)

    kargs2 = _kernel_args((Mblocks, Nblocks), op, ret, init, rret)
    kernel2 = _make_kernel(_reduce_kernel_cuda_MN, kargs2,
        _make_kname(name, "grid_reduce"))
    kernel2(kargs2...; threads = threads, blocks = (1, 1), shmem = shmem_size)

    CUDA.synchronize()
    return Base.Array(rret)[]
end

@inline function JACC.parallel_reduce(f::F, ::CUDATag,
        dims::NTuple{N, Integer}, x::Vararg{Any, NV}; op::OP, init, kw...) where {
        N, F, NV, OP}
    ids = CartesianIndices(dims)
    return JACC.parallel_reduce(JACC.ReduceKernel1DND{typeof(init)}(),
        prod(dims), ids, f, x...; op = op, init = init, kw...)
end

# COV_EXCL_START
@inline function _parallel_for_cuda(N, f, x...)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > N && return nothing
    @inline f(i, x...)
    return nothing
end

@inline function _parallel_for_cuda_MN(indexer::BlockIndexer2D, (M, N), f, x...)
    i, j = indexer()
    i > M && return nothing
    j > N && return nothing
    @inline f(i, j, x...)
    return nothing
end

@inline function _parallel_for_cuda_LMN((L, M, N), f, x...)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z
    i > L && return nothing
    j > M && return nothing
    k > N && return nothing
    @inline f(i, j, k, x...)
    return nothing
end

function _parallel_reduce_cuda(N, op, ret, f, x...)
    shmem_length = blockDim().x
    shared_mem = CuDynamicSharedArray(eltype(ret), shmem_length)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    ti = threadIdx().x
    # Only the first `nv` slots hold a value, the tree skips the rest.
    nv = min(shmem_length, N - (blockIdx().x - 1) * shmem_length)

    # Each thread accumulates elements in a register before the tree reduction.
    if i <= N
        tmp::eltype(ret) = @inline f(i, x...)
        i += gridDim().x * blockDim().x
        while i <= N
            tmp = op(tmp, @inline f(i, x...))
            i += gridDim().x * blockDim().x
        end
        @inbounds shared_mem[ti] = tmp
    end

    # Tree reduction over the block. `tn` starts at the largest power of two
    # not above the block size; the entries past it are folded into the front
    # first, so a block size that is not a power of two loses nothing.
    tn = one(shmem_length) << JACC.ilog2(shmem_length)
    sync_threads()
    if ti + tn <= nv
        @inbounds shared_mem[ti] = op(shared_mem[ti], shared_mem[ti + tn])
    end
    while tn > 1
        tn >>= 1
        sync_threads()
        if ti <= tn && ti + tn <= nv
            @inbounds shared_mem[ti] = op(shared_mem[ti], shared_mem[ti + tn])
        end
    end

    if ti == 1
        @inbounds ret[blockIdx().x] = shared_mem[ti]
    end
    return nothing
end

function _reduce_kernel_cuda(N, op, red, init, ret)
    shmem_length = blockDim().x
    shared_mem = CuDynamicSharedArray(eltype(ret), shmem_length)
    i = threadIdx().x
    nv = min(shmem_length, N)
    if i <= N
        tmp = @inbounds red[i]
        for ii in (i + shmem_length):shmem_length:N
            tmp = op(tmp, @inbounds red[ii])
        end
        @inbounds shared_mem[i] = tmp
    end

    # Tree reduction over the block. `tn` starts at the largest power of two
    # not above the block size; the entries past it are folded into the front
    # first, so a block size that is not a power of two loses nothing.
    tn = one(shmem_length) << JACC.ilog2(shmem_length)
    sync_threads()
    if i + tn <= nv
        @inbounds shared_mem[i] = op(shared_mem[i], shared_mem[i + tn])
    end
    while tn > 1
        tn >>= 1
        sync_threads()
        if i <= tn && i + tn <= nv
            @inbounds shared_mem[i] = op(shared_mem[i], shared_mem[i + tn])
        end
    end

    if i == 1
        @inbounds ret[1] = op(init, shared_mem[1])
    end
    return nothing
end

function _parallel_reduce_cuda_MN((M, N), op, ret, f, x...)
    shared_mem = CuDynamicSharedArray(eltype(ret), (16, 16))
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    ti = threadIdx().x
    tj = threadIdx().y
    bi = blockIdx().x
    bj = blockIdx().y

    # Only `mv` rows and `nv` columns hold a value, the tree skips the rest.
    mv = min(16, M - (bi - 1) * 16) % Int32
    nv = min(16, N - (bj - 1) * 16) % Int32

    if (i <= M && j <= N)
        tmp = @inline f(i, j, x...)
        @inbounds shared_mem[ti, tj] = tmp
    end

    for n in Int32.((8, 4, 2, 1))
        sync_threads()
        if ti <= min(n, mv) && tj <= min(n, nv)
            if ti + n <= mv && tj + n <= nv
                @inbounds shared_mem[ti, tj] = op(
                    shared_mem[ti, tj], shared_mem[ti + n, tj + n])
            end
            if tj + n <= nv
                @inbounds shared_mem[ti, tj] = op(
                    shared_mem[ti, tj], shared_mem[ti, tj + n])
            end
            if ti + n <= mv
                @inbounds shared_mem[ti, tj] = op(
                    shared_mem[ti, tj], shared_mem[ti + n, tj])
            end
        end
    end

    if (ti == 1 && tj == 1)
        @inbounds ret[bi, bj] = shared_mem[ti, tj]
    end
    return nothing
end

function _reduce_kernel_cuda_MN((M, N), op, red, init, ret)
    shared_mem = CuDynamicSharedArray(eltype(ret), (16, 16))
    i = threadIdx().x
    j = threadIdx().y

    mv = min(16, M) % Int32
    nv = min(16, N) % Int32
    if i <= M && j <= N
        tmp = @inbounds red[i, j]
        for ci in CartesianIndices((i:16:M, j:16:N))
            ci == CartesianIndex(i, j) && continue
            tmp = op(tmp, @inbounds red[ci])
        end
        @inbounds shared_mem[i, j] = tmp
    end

    for n in Int32.((8, 4, 2, 1))
        sync_threads()
        if i <= min(n, mv) && j <= min(n, nv)
            if i + n <= mv && j + n <= nv
                @inbounds shared_mem[i, j] = op(
                    shared_mem[i, j], shared_mem[i + n, j + n])
            end
            if j + n <= nv
                @inbounds shared_mem[i, j] = op(
                    shared_mem[i, j], shared_mem[i, j + n])
            end
            if i + n <= mv
                @inbounds shared_mem[i, j] = op(
                    shared_mem[i, j], shared_mem[i + n, j])
            end
        end
    end

    if (i == 1 && j == 1)
        @inbounds ret[1] = op(init, shared_mem[i, j])
    end
    return nothing
end

@inline function JACC.shared(::CUDATag, x::AbstractVector)
    len = length(x)
    shmem = CuDynamicSharedArray(eltype(x), len)
    # 1D kernel or 2D kernel at y == 1 (to avoid concurrent writes)
    if blockDim().y == 1 || threadIdx().y == 1
        for i in (threadIdx().x):(blockDim().x):len
            @inbounds shmem[i] = x[i]
        end
    end
    sync_threads()
    return shmem
end

@inline function JACC.shared(::CUDATag, x::AbstractMatrix)
    len = length(x)
    shmem = CuDynamicSharedArray(eltype(x), size(x))
    num_threads = blockDim().x * blockDim().y
    if blockDim().y == 1
        # TODO: 1D kernel with 2D array
    else
        if len <= num_threads
            i_local = threadIdx().x
            j_local = threadIdx().y
            @inbounds shmem[i_local, j_local] = x[i_local, j_local]
        else
            for i in (threadIdx().x):(blockDim().x):size(x, 1)
                for j in (threadIdx().y):(blockDim().y):size(x, 2)
                    @inbounds shmem[i, j] = x[i, j]
                end
            end
        end
    end
    sync_threads()
    return shmem
end
# COV_EXCL_STOP

JACC.sync_workgroup(::CUDATag) = CUDA.sync_threads()

JACC.array_type(::CUDATag) = CUDA.CuArray

JACC.array(::CUDATag, x::AbstractArray) = CUDA.CuArray(x)

include("experimental/experimental.jl")

end # module CUDAExt
