
module JACC

import Atomix: @atomic, @atomicswap, @atomicreplace

# module to set backend preferences
include("preferences.jl")

get_backend(backend::Symbol) = get_backend(Val(backend))
get_backend(backend::AbstractString) = get_backend(Symbol(backend))
get_backend_type(backend::Symbol) = get_backend_type(Val(backend))
get_backend_type(backend::AbstractString) = get_backend_type(Symbol(backend))

@inline default_backend() = get_backend(_backend_dispatchable)
@inline default_backend_type() = get_backend_type(_backend_dispatchable)

const IDims = Union{Integer, NTuple{2, Integer}, NTuple{3, Integer}}
const AllDims = Union{Integer, NTuple{N, Integer}} where {N}
const DimRange = Union{AbstractRange, NTuple{N, AbstractRange}} where {N}
const AnyRange = Union{AllDims, DimRange}

include("array.jl")
include("blas.jl")
include("multi.jl")
include("async.jl")
include("experimental/experimental.jl")

export array_type, array
export default_float
export @atomic, @atomicswap, @atomicreplace
export parallel_for, parallel_reduce
export shared
export LaunchSpec
export synchronize

public zeros, ones, fill
public to_device, to_host, transfer!
public @parallel_for, @parallel_reduce

ilog2(n::T) where {T <: Integer} = sizeof(T) * 8 - 1 - leading_zeros(n)

default_stream() = default_stream(default_backend_type())

create_stream() = create_stream(default_backend_type())

"""
    LaunchSpec{Backend}(; stream, threads = 0, blocks = 0, shmem_size = -1,
                        sync = true, maxthreads = 0)

How a `parallel_for` is launched. `threads`, `blocks` and `shmem_size` are
chosen by the backend when left at their defaults; `sync = false` returns
without waiting for the kernel. A launch doesn't change the spec, so the same
spec works for ranges of different sizes.

`maxthreads` caps the threads per block, passed to the compiler as
`__launch_bounds__` (CUDA C, HIP); `0` keeps the backend default. On CUDA
it sets `.maxntid` so ptxas can size registers for that block. On AMDGPU
(default 1024) a smaller cap frees registers: wave64 gets 128 VGPRs at
1024 threads, 512 at 256 or fewer. The chosen block never exceeds it;
backends without a bound ignore it.
"""
@kwdef mutable struct LaunchSpec{Backend}
    stream = default_stream(Backend)
    threads = 0
    blocks = 0
    shmem_size::Int = -1
    sync::Bool = true
    maxthreads::Int = 0
end

function Base.copy(spec::LaunchSpec{Backend}) where {Backend}
    return LaunchSpec{Backend}(spec.stream, spec.threads, spec.blocks,
        spec.shmem_size, spec.sync, spec.maxthreads)
end

launch_spec(; kw...) = LaunchSpec{default_backend_type()}(; kw...)

default_float(::Any) = Float64

@inline shared(x::AbstractArray) = shared(default_backend_type(), x)

sync_workgroup() = sync_workgroup(default_backend_type())

default_float() = default_float(default_backend_type())

synchronize(; kw...) = synchronize(default_backend_type(); kw...)

@inline function parallel_for(
        dims::AllDims, f::F, x::Vararg{Any, NV}; kw...) where {F, NV}
    parallel_for(f, dims, x...; kw...)
end

@inline function parallel_for(f::F, dims::NTuple{N, Integer},
        x::Vararg{Any, NV}; kw...) where {N, F, NV}
    ids = CartesianIndices(dims)
    @inline function _parallel_for_kernel_1d_nd(i, ids, f, x...)::Nothing
        @inline f(Tuple(@inbounds ids[i])..., x...)
        return nothing
    end
    parallel_for(_parallel_for_kernel_1d_nd, prod(dims), ids, f, x...; kw...)
end

@inline function parallel_for(
        f::F, dims::IDims, x::Vararg{Any, NV}; kw...) where {F, NV}
    parallel_for(f, default_backend_type(), dims, x...; kw...)
end

@inline function parallel_for(spec::LaunchSpec, dims::AllDims, f::F,
        x::Vararg{Any, NV}; kw...) where {F, NV}
    parallel_for(f, spec, dims, x...; kw...)
end

@inline function parallel_for(spec::LaunchSpec, dims::IDims, f::F,
        x::Vararg{Any, NV}; kw...) where {F, NV}
    parallel_for(f, spec, dims, x...; kw...)
end

@inline _range_kernel(i, range, f, x...) = @inbounds @inline f(range[i], x...)

@inline function parallel_for(
        f::F, range::AbstractRange, x::Vararg{Any, NV}; kw...) where {F, NV}
    parallel_for(_range_kernel, length(range), range, f, x...; kw...)
end

@inline function parallel_for(
        f::F, spec::LaunchSpec, range::AbstractRange,
        x::Vararg{Any, NV}; kw...) where {F, NV}
    parallel_for(_range_kernel, spec, length(range), range, f, x...; kw...)
end

struct _RangesKernel{N} end

@inline function (::_RangesKernel{N})(args...) where {N}
    @inbounds rt = args[N + 1]
    @inbounds f = args[N + 2]
    @inbounds return @inline f(getindex.(rt, args[1:N])..., args[(N + 3):end]...)
end

@inline function parallel_for(f::F, range::NTuple{N, AbstractRange},
        x::Vararg{Any, NV}; kw...) where {N, F, NV}
    parallel_for(_RangesKernel{N}(), length.(range), range, f, x...; kw...)
end

@inline function parallel_for(f::F, spec::LaunchSpec,
        range::NTuple{N, AbstractRange}, x::Vararg{Any, NV}; kw...) where {
        N, F, NV}
    parallel_for(
        _RangesKernel{N}(), spec, length.(range), range, f, x...; kw...)
end

@inline function parallel_for(;
        range::TR, f::F, args::Tuple, name = nothing, kw...) where {TR, F}
    parallel_for(f, launch_spec(; kw...), range, args...; name = name)
end

default_init(::Type{T}, ::typeof(+)) where {T} = zero(T)
default_init(::Type{T}, ::typeof(*)) where {T} = one(T)
default_init(::Type{T}, ::typeof(max)) where {T} = typemin(T)
default_init(::Type{T}, ::typeof(min)) where {T} = typemax(T)
default_init(op::Function) = default_init(default_float(), op)

abstract type ReduceWorkspace end

abstract type WkProp end
struct Managed <: WkProp end
struct Unmanaged <: WkProp end

reduce_workspace() = reduce_workspace(default_backend_type(), default_float()())

reduce_workspace(init::T) where {T} = reduce_workspace(default_backend_type(), init)

@kwdef mutable struct ParallelReduce{Backend, T, Op, R, W <: ReduceWorkspace}
    range::R = zeros(Int, R)
    op::Op = () -> nothing
    init::T = default_init(T, op)
    stream = default_stream(Backend)
    sync::Bool = true
    workspace::W = reduce_workspace(Backend, init)
end

@inline function reducer(;
        range, backend::Type{Backend} = default_backend_type(), type = nothing,
        op = +, init = nothing, kw...) where {Backend}
    _init = _resolve_init_type(op, type, init)
    _workspace = reduce_workspace(default_backend_type(), _init)
    ParallelReduce{
        Backend, typeof(_init), typeof(op), typeof(range), typeof(_workspace)}(;
        range = range, op = op, init = _init, workspace = _workspace, kw...)
end

@inline function reducer(::Type{T}, range::AllDims, op = +;
        init = default_init(T, op)) where {T}
    reducer(; type = T, range = range, op = op, init = init)
end

struct ReduceKernel1DND{T} end

@inline function (::ReduceKernel1DND{T})(i, ids, f, x...)::T where {T}
    return (@inline f(Tuple(@inbounds ids[i])..., x...))::T
end

function _parallel_reduce!(
        reducer::ParallelReduce, dims::NTuple{N, Integer}, f::F,
        x::Vararg{Any, NV}; kw...) where {N, F, NV}
    ids = CartesianIndices(dims)
    _parallel_reduce!(reducer, prod(dims),
        ReduceKernel1DND{typeof(reducer.init)}(), ids, f, x...; kw...)
end

@inline function (reducer::ParallelReduce)(f, x...; kw...)
    if any(<=(0), reducer.range)
        fill!(reducer.workspace.ret, reducer.init)
        return nothing
    end
    _parallel_reduce!(reducer, reducer.range, f, x...; kw...)
end

@inline function (reducer::ParallelReduce)(a::AbstractArray; kw...)
    reducer(elem_access, a; kw...)
end

function set_init!(reducer::ParallelReduce{B, T}, init) where {B, T}
    reducer.init = convert(T, init)
end

@inline function get_result(reducer::ParallelReduce{B, T}) where {B, T}
    get_result(reducer.workspace)::T
end

@inline _resolve_init_type(op, type, init) = convert(type, init)
@inline _resolve_init_type(op, type, init::Nothing) = default_init(type, op)
@inline _resolve_init_type(op, type::Nothing, init) = init
@inline _resolve_init_type(op, type::Nothing, init::Nothing) = default_init(op)

@inline function parallel_reduce(f::F, dims::AllDims, x::Vararg{Any, NV};
        type = nothing, op::OP = +, init = nothing, kw...) where {F, NV, OP}
    _init = _resolve_init_type(op, type, init)
    all(>(0), dims) || return _init
    return parallel_reduce(
        f, default_backend_type(), dims, x...; op = op, init = _init, kw...)
end

@inline function parallel_reduce(
        dims::AllDims, f::F, x::Vararg{Any, NV}; kw...) where {F, NV}
    return parallel_reduce(f, dims, x...; kw...)
end

@inline function parallel_reduce(
        f::F, spec::LaunchSpec{Backend}, dims::AllDims,
        x::Vararg{Any, NV}; type = nothing, op::OP = +, init = nothing,
        kw...) where {
        Backend, F, NV, OP}
    _init = _resolve_init_type(op, type, init)
    _workspace = JACC.reduce_workspace(Backend, _init)
    reducer = ParallelReduce{
        Backend, typeof(_init), typeof(op), typeof(dims), typeof(_workspace)}(;
        range = dims,
        op = op,
        init = _init,
        stream = spec.stream,
        sync = spec.sync,
        workspace = _workspace
    )
    reducer(f, x...; kw...)
    return reducer.workspace.ret
end

@inline function parallel_reduce(
        spec::LaunchSpec, dims::AllDims, f::F, x::Vararg{Any, NV}; kw...) where {
        F, NV}
    return parallel_reduce(f, spec, dims, x...; kw...)
end

@inline function parallel_reduce(
        f::F, range::AbstractRange, x::Vararg{Any, NV}; kw...) where {F, NV}
    parallel_reduce(_range_kernel, length(range), range, f, x...; kw...)
end

@inline function parallel_reduce(
        f::F, range::NTuple{N, AbstractRange},
        x::Vararg{Any, NV}; kw...) where {N, F, NV}
    parallel_reduce(_RangesKernel{N}(), length.(range), range, f, x...; kw...)
end

@inline function parallel_reduce(f::F, spec::LaunchSpec{TBackend},
        range::AbstractRange, x::Vararg{Any, NV}; kw...) where {TBackend, F, NV}
    parallel_reduce(_range_kernel, spec, length(range), range, f, x...; kw...)
end

@inline function parallel_reduce(f::F, spec::LaunchSpec{TBackend},
        range::NTuple{N, AbstractRange}, x::Vararg{Any, NV}; kw...) where {
        TBackend, N, F, NV}
    parallel_reduce(
        _RangesKernel{N}(), spec, length.(range), range, f, x...; kw...)
end

@inline function parallel_reduce(; range::TR, f::F, args::Tuple,
        type = nothing, op::OP = +, init = nothing, name = nothing,
        kw...) where {TR, F, OP}
    return parallel_reduce(
        f, launch_spec(; kw...), range, args...; type = type,
        op = op, init = init, name = name)
end

array_size(a::AbstractArray) = size(a)
array_size(a::AbstractVector) = length(a)

elem_access(i, a::AbstractVector) = a[i]
elem_access(i, j, a::AbstractMatrix) = a[i, j]
elem_access(i, j, k, a::AbstractArray{T, 3}) where {T} = a[i, j, k]
elem_access(args...) = args[end][args[1:(end - 1)]...]

@inline function parallel_reduce(
        op::OP, a::AbstractArray; range = array_size(a),
        init = default_init(eltype(a), op), kw...) where {OP}
    return parallel_reduce(elem_access, range, a; op = op, init = init, kw...)
end

@inline parallel_reduce(a::AbstractArray; kw...) = parallel_reduce(+, a; kw...)

@inline function parallel_reduce(spec::LaunchSpec, op::OP, a::AbstractArray;
        init = default_init(eltype(a), op), kw...) where {OP}
    return parallel_reduce(
        elem_access, spec, array_size(a), a; op = op, init = init, kw...)
end

@inline function parallel_reduce(spec::LaunchSpec, a::AbstractArray; kw...)
    return parallel_reduce(spec, +, a; kw...)
end

include("threads/threads.jl")

include("macro.jl")

end # module JACC
