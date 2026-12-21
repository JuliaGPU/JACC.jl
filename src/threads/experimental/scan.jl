function JACC.Experimental.parallel_scan(
        f::F, ::Type{ThreadsBackend}, N::Integer, x::Vararg{Any, NV};
        op::OP, init, name = nothing) where {F, NV, OP}
    if Threads.nthreads() == 1 || N == 0
        return _serial_scan(f, N, init, x...)
    else
        return _chunk_scan(f, N, op, init, x...)
    end
end

@inline function _serial_scan(f, N, init, x...)
    partial = Ref(init)
    for i in 1:N
        @inline f(i, partial, true, x...)
    end
    return partial[]
end

# neutral chunk starts so init counts once; max and min don't need them
@inline function _chunk_start(op::Union{typeof(+), typeof(*)}, init)
    return JACC.default_init(typeof(init), op)
end
@inline _chunk_start(op, init) = init

@inline function _chunk_scan(f, N, op, init, x...)
    chunks = collect(Base.Iterators.partition(1:N, cld(N, Threads.nthreads())))
    nchunks = length(chunks)
    partials = Vector{typeof(init)}(undef, nchunks)
    start = _chunk_start(op, init)
    Polyester.@batch for n in 1:nchunks
        partial = Ref(start)
        for i in chunks[n]
            @inline f(i, partial, false, x...)
        end
        @inbounds partials[n] = partial[]
    end
    offset = init
    for n in 1:nchunks
        @inbounds chunk_total = partials[n]
        @inbounds partials[n] = offset
        offset = op(offset, chunk_total)
    end
    Polyester.@batch for n in 1:nchunks
        partial = Ref(@inbounds partials[n])
        for i in chunks[n]
            @inline f(i, partial, true, x...)
        end
        @inbounds partials[n] = partial[]
    end
    return @inbounds partials[nchunks]
end
