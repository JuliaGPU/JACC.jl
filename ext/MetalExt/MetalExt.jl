module MetalExt

using JACC, Metal

const MetalTag = Type{MetalBackend}
JACC.get_backend(::Val{:metal}) = MetalBackend()
JACC.get_backend_type(::Val{:metal}) = MetalBackend

include("array.jl")

default_stream() = Metal.global_queue(Metal.device())

JACC.default_stream(::MetalTag) = default_stream()

function JACC.create_stream(::MetalTag)
    Metal.MTL.MTLCommandQueue(Metal.device())
end

function JACC.synchronize(::MetalTag)
    Metal.synchronize()
end

@inline function _make_kernel(kernel_function, kargs, ::Nothing)
    p_tt = Tuple{Core.Typeof.(Metal.mtlconvert.((kargs)))...}
    return Metal.mtlfunction(kernel_function, p_tt)
end

@inline function _make_kernel(kernel_function, kargs, kname::AbstractString)
    p_tt = Tuple{Core.Typeof.(Metal.mtlconvert.((kargs)))...}
    return Metal.mtlfunction(kernel_function, p_tt; name = kname)
end

@inline function _kernel_maxthreads(kernel_function, kargs, kname)
    p_kernel = _make_kernel(kernel_function, kargs, kname)
    return (p_kernel, p_kernel.maxthreads)
end

@inline function _launch(::Nothing, threads, groups, f, args...)
    @metal threads=threads groups=groups f(args...)
end

@inline function _launch(kname::AbstractString, threads, groups, f, args...)
    @metal name=kname threads=threads groups=groups f(args...)
end

function JACC.parallel_for(f::F, ::MetalTag, N::Integer, x::Vararg{Any, NV};
        name = nothing) where {F, NV}
    N > 0 || return nothing
    kargs = (N, f, x...)
    kernel, max_threads = _kernel_maxthreads(_parallel_for_metal, kargs, name)
    threads = min(N, max_threads)
    groups = cld(N, threads)
    kernel(kargs...; threads = threads, groups = groups)
    Metal.synchronize()
end

function JACC.parallel_for(
        f::F, ::MetalTag, (M, N)::NTuple{2, Integer},
        x::Vararg{Any, NV}; name = nothing) where {F, NV}
    (M > 0 && N > 0) || return nothing
    kargs = (M, N, f, x...)
    kernel, max_threads = _kernel_maxthreads(
        _parallel_for_metal_MN, kargs, name)
    maxItems = 32
    Mthreads = min(M, maxItems)
    Nthreads = min(N, maxItems, fld(max_threads, Mthreads))
    threads = (Mthreads, Nthreads)
    Mblocks = cld(M, threads[1])
    Nblocks = cld(N, threads[2])
    blocks = (Mblocks, Nblocks)

    kernel(kargs...; threads = threads, groups = blocks)
    Metal.synchronize()
end

function JACC.parallel_for(
        f::F, ::MetalTag, (L, M, N)::NTuple{3, Integer},
        x::Vararg{Any, NV}; name = nothing) where {F, NV}
    (L > 0 && M > 0 && N > 0) || return nothing
    kargs = (L, M, N, f, x...)
    kernel, max_threads = _kernel_maxthreads(
        _parallel_for_metal_LMN, kargs, name)
    maxItems = 32
    Lthreads = min(L, maxItems)
    Mthreads = min(M, maxItems, fld(max_threads, Lthreads))
    Nthreads = 1
    threads = (Lthreads, Mthreads, Nthreads)
    Lblocks = cld(L, threads[1])
    Mblocks = cld(M, threads[2])
    Nblocks = cld(N, threads[3])
    blocks = (Lblocks, Mblocks, Nblocks)

    kernel(kargs...; threads = threads, groups = blocks)
    Metal.synchronize()
end

function JACC.parallel_for(
        f::F, spec::LaunchSpec{MetalBackend}, N::Integer,
        x::Vararg{Any, NV}; name = nothing) where {F, NV}
    N > 0 || return nothing
    kargs = (N, f, x...)
    kernel, max_threads = _kernel_maxthreads(_parallel_for_metal, kargs, name)
    if spec.threads == 0
        maxItems = max_threads
        spec.threads = min(N, maxItems)
    end
    if spec.blocks == 0
        spec.blocks = cld(N, spec.threads)
    end

    kernel(kargs...; threads = spec.threads, groups = spec.blocks, queue = spec.stream)

    if spec.sync
        Metal.synchronize()
    end
end

function JACC.parallel_for(
        f::F, spec::LaunchSpec{MetalBackend},
        (M, N)::NTuple{2, Integer}, x::Vararg{Any, NV};
        name = nothing) where {F, NV}
    (M > 0 && N > 0) || return nothing
    kargs = (M, N, f, x...)
    kernel, max_threads = _kernel_maxthreads(
        _parallel_for_metal_MN, kargs, name)
    if spec.threads == 0
        maxItems = 32
        Mthreads = min(M, maxItems)
        Nthreads = min(N, maxItems, fld(max_threads, Mthreads))
        spec.threads = (Mthreads, Nthreads)
    end
    if spec.blocks == 0
        Mblocks = cld(M, spec.threads[1])
        Nblocks = cld(N, spec.threads[2])
        spec.blocks = (Mblocks, Nblocks)
    end

    kernel(kargs...; threads = spec.threads, groups = spec.blocks, queue = spec.stream)

    if spec.sync
        Metal.synchronize()
    end
end

function JACC.parallel_for(
        f::F, spec::LaunchSpec{MetalBackend},
        (L, M, N)::NTuple{3, Integer}, x::Vararg{Any, NV};
        name = nothing) where {F, NV}
    (L > 0 && M > 0 && N > 0) || return nothing
    kargs = (L, M, N, f, x...)
    kernel, max_threads = _kernel_maxthreads(
        _parallel_for_metal_LMN, kargs, name)
    if spec.threads == 0
        maxItems = 32
        Lthreads = min(L, maxItems)
        Mthreads = min(M, maxItems, fld(max_threads, Lthreads))
        Nthreads = 1
        spec.threads = (Lthreads, Mthreads, Nthreads)
    end
    if spec.blocks == 0
        Lblocks = cld(L, spec.threads[1])
        Mblocks = cld(M, spec.threads[2])
        Nblocks = cld(N, spec.threads[3])
        spec.blocks = (Lblocks, Mblocks, Nblocks)
    end

    kernel(kargs...; threads = spec.threads, groups = spec.blocks, queue = spec.stream)

    if spec.sync
        Metal.synchronize()
    end
end

mutable struct MetalReduceWorkspace{T, TP <: JACC.WkProp} <:
               JACC.ReduceWorkspace
    tmp::Metal.MtlArray{T}
    ret::Metal.MtlArray{T}
end

function JACC.reduce_workspace(::MetalTag, init::T) where {T}
    MetalReduceWorkspace{T, JACC.Managed}(
        Metal.MtlArray{T}(undef, 0), Metal.MtlArray{T}([init]))
end

function JACC.reduce_workspace(::MetalTag, tmp::Metal.MtlArray{T},
        init::Metal.MtlArray{T}) where {T}
    MetalReduceWorkspace{T, JACC.Unmanaged}(tmp, init)
end

@inline function _init!(
        wk::MetalReduceWorkspace{T, JACC.Managed}, groups, init) where {T}
    if length(wk.tmp) != prod(groups)
        wk.tmp = Metal.MtlArray{typeof(init)}(undef, groups)
    end
    return nothing
end

@inline function _init!(
        wk::MetalReduceWorkspace{T, JACC.Unmanaged}, groups, init) where {T}
    nothing
end

JACC.get_result(wk::MetalReduceWorkspace) = Base.Array(wk.ret)[]

_make_kname(base::AbstractString, sfx::AbstractString) = base * "__" * sfx
_make_kname(::Nothing, ::AbstractString) = nothing

# the kernels' tree needs threads == shmem_length, a power of two
function _reduce_kernels(N, op, tmp, init, ret, f, x...; name)
    threads = 512
    while true
        kargs1 = (Val(threads), N, op, tmp, f, x...)
        kernel1,
        threads1 = _kernel_maxthreads(_parallel_reduce_metal, kargs1,
            _make_kname(name, "block_reduce"))

        kargs2 = (Val(threads), 1, op, tmp, init, ret)
        kernel2,
        threads2 = _kernel_maxthreads(_reduce_kernel_metal, kargs2,
            _make_kname(name, "grid_reduce"))

        fit = prevpow(2, min(threads1, threads2, threads))
        if fit == threads
            return kernel1, kernel2, threads
        end
        threads = fit
    end
end

function JACC._parallel_reduce!(reducer::JACC.ParallelReduce{MetalBackend},
        N::Integer, f::F, x::Vararg{Any, NV}; name = nothing) where {F, NV}
    wk = reducer.workspace
    op = reducer.op
    init = reducer.init

    kernel1,
    kernel2,
    threads = _reduce_kernels(N, op, wk.tmp, init, wk.ret, f, x...; name)
    groups = cld(N, threads)

    _init!(wk, groups, init)

    kernel1(Val(threads), N, op, wk.tmp, f, x...; threads = threads,
        groups = groups, queue = reducer.stream)
    kernel2(Val(threads), groups, op, wk.tmp, init, wk.ret; threads = threads,
        groups = 1, queue = reducer.stream)

    if reducer.sync
        Metal.synchronize()
    end

    return nothing
end

function JACC.parallel_reduce(
        f::F, ::MetalTag, N::Integer, x::Vararg{Any, NV}; op::OP, init,
        name = nothing) where {F, NV, OP}
    ret_inst = Metal.MtlArray{typeof(init)}(undef, 0)
    rret = Metal.MtlArray([init])
    kernel1,
    kernel2,
    threads = _reduce_kernels(N, op, ret_inst, init, rret, f, x...; name)
    groups = cld(N, threads)

    ret = Metal.MtlArray{typeof(init)}(undef, groups)

    kernel1(Val(threads), N, op, ret, f, x...;
        threads = threads, groups = groups)
    kernel2(Val(threads), groups, op, ret, init,
        rret; threads = threads, groups = 1)
    Metal.synchronize()

    return Base.Array(rret)[]
end

function JACC._parallel_reduce!(reducer::JACC.ParallelReduce{MetalBackend},
        (M, N)::NTuple{2, Integer}, f::F, x::Vararg{Any, NV}; name = nothing) where {
        F, NV}
    wk = reducer.workspace
    op = reducer.op
    init = reducer.init
    numItems = 16
    Mitems = numItems
    Nitems = numItems
    threads = (Mitems, Nitems)
    Mgroups = cld(M, threads[1])
    Ngroups = cld(N, threads[2])
    groups = (Mgroups, Ngroups)

    _init!(wk, groups, init)

    kargs1 = ((M, N), op, wk.tmp, f, x...)
    kernel1 = _make_kernel(_parallel_reduce_metal_MN, kargs1, _make_kname(name, "block_reduce"))
    kernel1(kargs1...; threads = threads, groups = groups, queue = reducer.stream)

    kargs2 = (groups, op, wk.tmp, init, wk.ret)
    kernel2 = _make_kernel(_reduce_kernel_metal_MN, kargs2, _make_kname(name, "grid_reduce"))
    kernel2(kargs2...; threads = threads, groups = (1, 1), queue = reducer.stream)

    if reducer.sync
        Metal.synchronize()
    end

    return nothing
end

function JACC.parallel_reduce(f::F, ::MetalTag, (M, N)::NTuple{2, Integer},
        x::Vararg{Any, NV}; op::OP, init, name = nothing) where {F, NV, OP}
    numItems = 16
    Mitems = numItems
    Nitems = numItems
    items = (Mitems, Nitems)
    Mgroups = cld(M, Mitems)
    Ngroups = cld(N, Nitems)
    groups = (Mgroups, Ngroups)

    ret = Metal.MtlArray{typeof(init)}(undef, groups)
    rret = Metal.MtlArray([init])

    kargs1 = ((M, N), op, ret, f, x...)
    kernel1 = _make_kernel(_parallel_reduce_metal_MN, kargs1, _make_kname(name, "block_reduce"))
    kernel1(kargs1...; threads = items, groups = groups)

    kargs2 = (groups, op, ret, init, rret)
    kernel2 = _make_kernel(_reduce_kernel_metal_MN, kargs2, _make_kname(name, "grid_reduce"))
    kernel2(kargs2...; threads = items, groups = (1, 1))

    Metal.synchronize()
    return Base.Array(rret)[]
end

@inline function JACC.parallel_reduce(f::F, ::MetalTag,
        dims::NTuple{N, Integer}, x::Vararg{Any, NV}; op::OP, init, kw...) where {
        N, F, NV, OP}
    ids = CartesianIndices(dims)
    return JACC.parallel_reduce(JACC.ReduceKernel1DND{typeof(init)}(),
        prod(dims), ids, f, x...; op = op, init = init, kw...)
end

# COV_EXCL_START
function _parallel_reduce_metal(
        ::Val{shmem_length}, N, op, ret, f, x...) where {shmem_length}
    shared_mem = MtlThreadGroupArray(eltype(ret), shmem_length)
    i = thread_position_in_grid().x
    ti = thread_position_in_threadgroup().x
    # Only the first `nv` slots hold a value, the tree skips the rest.
    nv = min(shmem_length,
        N - (threadgroup_position_in_grid().x - 1) * shmem_length)

    if i <= N
        tmp = @inline f(i, x...)
        @inbounds shared_mem[ti] = tmp
    end

    # Tree reduction over the block. `tn` starts at the largest power of two
    # not above the block size; the entries past it are folded into the front
    # first, so a block size that is not a power of two loses nothing.
    tn = one(shmem_length) << JACC.ilog2(shmem_length)
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    if ti + tn <= nv
        @inbounds shared_mem[ti] = op(shared_mem[ti], shared_mem[ti + tn])
    end
    while tn > 1
        tn >>= 1
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        if ti <= tn && ti + tn <= nv
            @inbounds shared_mem[ti] = op(shared_mem[ti], shared_mem[ti + tn])
        end
    end

    if (ti == 1)
        @inbounds ret[threadgroup_position_in_grid().x] = shared_mem[ti]
    end
    return nothing
end

function _reduce_kernel_metal(
        ::Val{shmem_length}, N, op, red, init, ret) where {shmem_length}
    shared_mem = MtlThreadGroupArray(eltype(ret), shmem_length)
    i = thread_position_in_grid().x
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
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    if i + tn <= nv
        @inbounds shared_mem[i] = op(shared_mem[i], shared_mem[i + tn])
    end
    while tn > 1
        tn >>= 1
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        if i <= tn && i + tn <= nv
            @inbounds shared_mem[i] = op(shared_mem[i], shared_mem[i + tn])
        end
    end

    if (i == 1)
        @inbounds ret[1] = op(init, shared_mem[1])
    end
    return nothing
end

function _parallel_reduce_metal_MN((M, N), op, ret, f, x...)
    shared_mem = MtlThreadGroupArray(eltype(ret), (16, 16))
    i = thread_position_in_grid().x
    j = thread_position_in_grid().y
    ti = thread_position_in_threadgroup().x
    tj = thread_position_in_threadgroup().y
    bi = threadgroup_position_in_grid().x
    bj = threadgroup_position_in_grid().y

    # Only `mv` rows and `nv` columns hold a value, the tree skips the rest.
    mv = min(16, M - (bi - 1) * 16) % UInt32
    nv = min(16, N - (bj - 1) * 16) % UInt32

    if (i <= M && j <= N)
        tmp = @inline f(i, j, x...)
        @inbounds shared_mem[ti, tj] = tmp
    end

    for n in UInt32.((8, 4, 2, 1))
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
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

function _reduce_kernel_metal_MN((M, N), op, red, init, ret)
    shared_mem = MtlThreadGroupArray(eltype(ret), (16, 16))
    i = thread_position_in_threadgroup().x
    j = thread_position_in_threadgroup().y

    mv = min(16, M) % UInt32
    nv = min(16, N) % UInt32
    if i <= M && j <= N
        tmp = @inbounds red[i, j]
        for ci in CartesianIndices((i:16:M, j:16:N))
            ci == CartesianIndex(i, j) && continue
            tmp = op(tmp, @inbounds red[ci])
        end
        @inbounds shared_mem[i, j] = tmp
    end

    for n in UInt32.((8, 4, 2, 1))
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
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

function _parallel_for_metal(N, f, x...)
    i = Metal.thread_position_in_grid_1d()
    if i > N
        return nothing
    end
    @inline f(i, x...)
    return nothing
end

function _parallel_for_metal_MN(M, N, f, x...)
    i = Metal.thread_position_in_grid().x
    j = Metal.thread_position_in_grid().y
    if i > M || j > N
        return nothing
    end
    @inline f(i, j, x...)
    return nothing
end

function _parallel_for_metal_LMN(L, M, N, f, x...)
    i = Metal.thread_position_in_grid().x
    j = Metal.thread_position_in_grid().y
    k = Metal.thread_position_in_grid().z
    if i > L || j > M || k > N
        return nothing
    end
    @inline f(i, j, k, x...)
    return nothing
end
# COV_EXCL_STOP

function JACC.default_float(::MetalTag)
    return Float32
end

@inline function JACC.shared(::MetalTag, x::AbstractArray)
    shmem = Metal.mtl(x; storage = Metal.SharedStorage)
    # Metal.threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    return shmem
end

JACC.sync_workgroup(::MetalTag) = Metal.threadgroup_barrier(Metal.MemoryFlagThreadGroup)

JACC.array_type(::MetalTag) = Metal.MtlArray

function _compute_array_storage()
    preferences = get(
        JACC.Preferences.Backend._EXT_PREFS[], "metal", Dict{Symbol, Any}())
    value = get(preferences, :storage, "")
    value isa Union{AbstractString, Symbol} || throw(ArgumentError(
        "Invalid Metal array storage: $(repr(value)); " *
        "expected :private or :shared"))
    storage = lowercase(String(value))
    storage in ("private", "shared", "") || throw(ArgumentError(
        "Invalid Metal array storage: $(repr(value)); " *
        "expected :private or :shared"))
    return storage
end

# Cached module global rather than a plain module-load-once value: `storage`
# is one of the extension preferences `set_backend` is documented (and
# tested, see array_storage_preference in test/backend/metal.jl) to apply
# live within the same Julia session, without a restart. _EXT_PREFS_GENERATION
# is bumped on every write, so this stays a cheap Int comparison on the
# array-allocation hot path instead of a Dict lookup plus revalidation on
# every call, while still tracking live changes.
const _ARRAY_STORAGE_CACHE = Ref{Tuple{Int, String}}((-1, ""))

function _array_storage()
    generation = JACC.Preferences.Backend._EXT_PREFS_GENERATION[]
    cached_generation, cached_value = _ARRAY_STORAGE_CACHE[]
    if cached_generation == generation
        return cached_value
    end
    value = _compute_array_storage()
    _ARRAY_STORAGE_CACHE[] = (generation, value)
    return value
end

function JACC._array(::MetalTag, x::AbstractArray)
    storage = _array_storage()
    if storage == "shared"
        return Metal.MtlArray{eltype(x), ndims(x), Metal.SharedStorage}(x)
    elseif storage == "private"
        return Metal.MtlArray{eltype(x), ndims(x), Metal.PrivateStorage}(x)
    else
        return Metal.MtlArray{eltype(x), ndims(x), Metal.DefaultStorageMode}(x)
    end
end

JACC._array(::MetalTag, x::Metal.MtlArray) = x
JACC.array(backend::MetalTag, x::Base.Array) = JACC._array(backend, x)
JACC.array(::MetalTag, x::Metal.MtlArray) = x

include("experimental/experimental.jl")

end # module MetalExt
