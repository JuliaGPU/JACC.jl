import JACC: AllDims, default_backend_type

@inline _resolve_init_type(op, init::Nothing) = JACC.default_init(op)
@inline _resolve_init_type(op, init) = init

@inline function parallel_scan(f::F, dims::AllDims, x::Vararg{Any, NV};
        op::OP = +, init = nothing) where {F, NV, OP}
    _init = _resolve_init_type(op, init)
    return parallel_scan(f, default_backend_type(), dims, x...; op = op, init = _init)
end

@inline function parallel_scan(
        dims::AllDims, f::F, x::Vararg{Any, NV}; kw...) where {F, NV}
    return parallel_scan(f, dims, x...; kw...)
end

# parallel_scan(LaunchSpec)

@inline function _range_scan_kernel(i, partial, is_final, range, f, x...)
    @inbounds f(range[i], partial, is_final, x...)
end

@inline function parallel_scan(
        f::F, range::AbstractRange, x::Vararg{Any, NV}; kw...) where {F, NV}
    parallel_scan(_range_scan_kernel, length(range), range, f, x...; kw...)
end

# @inline function parallel_scan(f, range::NTuple{N, AbstractRange}, x...; kw...) where {N}
#     parallel_scan(_RangesKernel{N}(), length.(range), range, f, x...; kw...)
# end

# parallel_scan(LaunchSpec)

# @inline function parallel_scan(; range::TR, f, args::Tuple, type = nothing,
#         op = +, init = nothing, name = nothing, kw...) where {TR}
#     parallel_scan(f, launch_spec(; kw...), range, args...; type = type, op = op,
#                   init = init, name = name)
# end

struct ElemScanInclusive{Op}
    op::Op
end

@inline function (f::ElemScanInclusive)(i, partial, is_final, a)
    @inbounds partial[] = f.op(partial[], a[i])
    if is_final
        @inbounds a[i] = partial[]
    end
end

struct ElemScanExclusive{Op}
    op::Op
end

@inline function (f::ElemScanExclusive)(i, partial, is_final, a)
    @inbounds ai = a[i]
    if is_final
        @inbounds a[i] = partial[]
    end
    @inbounds partial[] = f.op(partial[], ai)
end

@inline function parallel_scan(op::OP, a::AbstractArray;
        init = JACC.default_init(eltype(a), op), inclusive = true, kw...) where {OP}
    if inclusive
        parallel_scan(ElemScanInclusive(op), JACC.array_size(a), a; op = op,
            init = init, kw...)
    else
        parallel_scan(ElemScanExclusive(op), JACC.array_size(a), a; op = op,
            init = init, kw...)
    end
end

@inline parallel_scan(a::AbstractArray; kw...) = parallel_scan(+, a; kw...)
