using AMDGPU

function axpy_amdgpu_kernel(SIZE::Integer, alpha, x, y)
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    i > SIZE && return nothing
    axpy(i, alpha, x, y)
    return nothing
end

function axpy_amdgpu(SIZE::Integer, alpha, x, y)
    maxPossibleThreads = 512
    threads = min(SIZE, maxPossibleThreads)
    blocks = ceil(Int, SIZE / threads)
    AMDGPU.@sync @roc groupsize=threads gridsize=blocks axpy_amdgpu_kernel(
        SIZE, alpha, x, y)
end

function axpy_amdgpu_kernel((M, N)::NTuple{2, Integer}, alpha, x, y)
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    j = (workgroupIdx().y - 1) * workgroupDim().y + workitemIdx().y
    i > M && return nothing
    j > N && return nothing
    axpy(i, j, alpha, x, y)
    return nothing
end

function axpy_amdgpu((M, N)::NTuple{2, Integer}, alpha, x, y)
    maxPossibleThreads = 16
    Mthreads = min(M, maxPossibleThreads)
    Nthreads = min(N, maxPossibleThreads)
    threads = (Mthreads, Nthreads)
    Mblocks = cld(M, Mthreads)
    Nblocks = cld(N, Nthreads)
    blocks = (Mblocks, Nblocks)
    AMDGPU.@sync @roc groupsize=threads gridsize=blocks axpy_amdgpu_kernel(
        (M, N), alpha, x, y)
end

push!(JACCBench.axpy_comps, axpy_amdgpu)

# Sums shared_mem[1:512] into shared_mem[1].
function block_sum_amdgpu!(shared_mem, ti)
    AMDGPU.sync_workgroup()
    if (ti <= 256)
        shared_mem[ti] += shared_mem[ti + 256]
    end
    AMDGPU.sync_workgroup()
    if (ti <= 128)
        shared_mem[ti] += shared_mem[ti + 128]
    end
    AMDGPU.sync_workgroup()
    if (ti <= 64)
        shared_mem[ti] += shared_mem[ti + 64]
    end
    AMDGPU.sync_workgroup()
    if (ti <= 32)
        shared_mem[ti] += shared_mem[ti + 32]
    end
    AMDGPU.sync_workgroup()
    if (ti <= 16)
        shared_mem[ti] += shared_mem[ti + 16]
    end
    AMDGPU.sync_workgroup()
    if (ti <= 8)
        shared_mem[ti] += shared_mem[ti + 8]
    end
    AMDGPU.sync_workgroup()
    if (ti <= 4)
        shared_mem[ti] += shared_mem[ti + 4]
    end
    AMDGPU.sync_workgroup()
    if (ti <= 2)
        shared_mem[ti] += shared_mem[ti + 2]
    end
    AMDGPU.sync_workgroup()
    if (ti == 1)
        shared_mem[ti] += shared_mem[ti + 1]
    end
    return nothing
end

function dot_amdgpu_kernel(SIZE::Integer, ret, x, y)
    shared_mem = @ROCDynamicLocalArray(Float64, 512, false)
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    ti = workitemIdx().x
    tmp::Float64 = 0.0
    while i <= SIZE
        tmp += @inbounds x[i] * y[i]
        i += gridGroupDim().x * workgroupDim().x
    end
    shared_mem[ti] = tmp
    block_sum_amdgpu!(shared_mem, ti)
    if (ti == 1)
        ret[workgroupIdx().x] = shared_mem[ti]
    end
    return nothing
end

function sum_amdgpu_kernel(SIZE::Integer, ret, x)
    shared_mem = @ROCDynamicLocalArray(Float64, 512, false)
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    ti = workitemIdx().x
    tmp::Float64 = 0.0
    while i <= SIZE
        tmp += @inbounds x[i]
        i += gridGroupDim().x * workgroupDim().x
    end
    shared_mem[ti] = tmp
    block_sum_amdgpu!(shared_mem, ti)
    if (ti == 1)
        ret[workgroupIdx().x] = shared_mem[ti]
    end
    return nothing
end

function amdgpu_reduce_kernel(SIZE::Integer, red, ret)
    shared_mem = @ROCDynamicLocalArray(Float64, 512, false)
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    ii = i
    tmp::Float64 = 0.0
    while ii <= SIZE
        tmp += @inbounds red[ii]
        ii += 512
    end
    shared_mem[i] = tmp
    AMDGPU.sync_workgroup()
    if (i <= 256)
        shared_mem[i] += shared_mem[i + 256]
    end
    AMDGPU.sync_workgroup()
    if (i <= 128)
        shared_mem[i] += shared_mem[i + 128]
    end
    AMDGPU.sync_workgroup()
    if (i <= 64)
        shared_mem[i] += shared_mem[i + 64]
    end
    AMDGPU.sync_workgroup()
    if (i <= 32)
        shared_mem[i] += shared_mem[i + 32]
    end
    AMDGPU.sync_workgroup()
    if (i <= 16)
        shared_mem[i] += shared_mem[i + 16]
    end
    AMDGPU.sync_workgroup()
    if (i <= 8)
        shared_mem[i] += shared_mem[i + 8]
    end
    AMDGPU.sync_workgroup()
    if (i <= 4)
        shared_mem[i] += shared_mem[i + 4]
    end
    AMDGPU.sync_workgroup()
    if (i <= 2)
        shared_mem[i] += shared_mem[i + 2]
    end
    AMDGPU.sync_workgroup()
    if (i == 1)
        shared_mem[i] += shared_mem[i + 1]
        ret[1] = shared_mem[1]
    end
    return nothing
end

function reduce_amdgpu(kernel_f, SIZE::Integer, x...)
    threads = 512
    shmem = threads * sizeof(Float64)
    kernel = @roc launch=false kernel_f(SIZE, AMDGPU.ROCArray{Float64}(undef, 0), x...)
    # Fill every CU once; each thread strides over the rest of the elements.
    n = Ref{Cint}()
    AMDGPU.HIP.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
        n, kernel.fun, threads, shmem)
    ncu = AMDGPU.HIP.attribute(AMDGPU.device(),
        AMDGPU.HIP.hipDeviceAttributeMultiprocessorCount)
    blocks = max(1, min(cld(SIZE, threads), Int(n[]) * ncu))
    # No fill: every block writes its slot, and the grid reduce writes rret.
    ret = AMDGPU.ROCArray{Float64}(undef, blocks)
    rret = AMDGPU.ROCArray{Float64}(undef, 1)
    kernel(SIZE, ret, x...; groupsize = threads, gridsize = blocks, shmem = shmem)
    AMDGPU.@sync @roc groupsize=threads gridsize=1 shmem=shmem amdgpu_reduce_kernel(blocks, ret, rret)
    return Base.Array(rret)[]
end

dot_amdgpu(SIZE::Integer, x, y) = reduce_amdgpu(dot_amdgpu_kernel, SIZE, x, y)
sum_amdgpu(SIZE::Integer, x) = reduce_amdgpu(sum_amdgpu_kernel, SIZE, x)

function dot_amdgpu_kernel((M, N)::NTuple{2, Integer}, ret, x, y)
    shared_mem = @ROCDynamicLocalArray(Float64, 16*16, false)
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    j = (workgroupIdx().y - 1) * workgroupDim().y + workitemIdx().y
    ti = workitemIdx().x
    tj = workitemIdx().y
    bi = workgroupIdx().x
    bj = workgroupIdx().y

    tmp::Float64 = 0.0
    shared_mem[((ti - 1) * 16) + tj] = tmp

    if (i <= M && j <= N)
        tmp = @inbounds x[i, j] * y[i, j]
        shared_mem[(ti - 1) * 16 + tj] = tmp
    end
    AMDGPU.sync_workgroup()
    if (ti <= 8 && tj <= 8 && ti + 8 <= M && tj + 8 <= N)
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti + 7) * 16) + (tj + 8)]
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti - 1) * 16) + (tj + 8)]
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti + 7) * 16) + tj]
    end
    AMDGPU.sync_workgroup()
    if (ti <= 4 && tj <= 4 && ti + 4 <= M && tj + 4 <= N)
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti + 3) * 16) + (tj + 4)]
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti - 1) * 16) + (tj + 4)]
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti + 3) * 16) + tj]
    end
    AMDGPU.sync_workgroup()
    if (ti <= 2 && tj <= 2 && ti + 2 <= M && tj + 2 <= N)
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti + 1) * 16) + (tj + 2)]
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti - 1) * 16) + (tj + 2)]
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti + 1) * 16) + tj]
    end
    AMDGPU.sync_workgroup()
    if (ti == 1 && tj == 1 && ti + 1 <= M && tj + 1 <= N)
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[ti * 16 + (tj + 1)]
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[((ti - 1) * 16) + (tj + 1)]
        shared_mem[((ti - 1) * 16) + tj] += shared_mem[ti * 16 + tj]
        ret[bi, bj] = shared_mem[((ti - 1) * 16) + tj]
    end
    return nothing
end

function reduce_kernel((M, N)::NTuple{2, Integer}, red, ret)
    shared_mem = @ROCDynamicLocalArray(Float64, 16*16, false)
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    j = (workgroupIdx().y - 1) * workgroupDim().y + workitemIdx().y
    ii = i
    jj = j

    tmp::Float64 = 0.0
    shared_mem[(i - 1) * 16 + j] = tmp

    if M > 16 && N > 16
        while ii <= M
            jj = workitemIdx().y
            while jj <= N
                tmp = tmp + @inbounds red[ii, jj]
                jj += 16
            end
            ii += 16
        end
    elseif M > 16
        while ii <= N
            tmp = tmp + @inbounds red[ii, jj]
            ii += 16
        end
    elseif N > 16
        while jj <= N
            tmp = tmp + @inbounds red[ii, jj]
            jj += 16
        end
    elseif M <= 16 && N <= 16
        if i <= M && j <= N
            tmp = tmp + @inbounds red[i, j]
        end
    end
    shared_mem[(i - 1) * 16 + j] = tmp
    AMDGPU.sync_workgroup()
    if (i <= 8 && j <= 8)
        if (i + 8 <= M && j + 8 <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i + 7) * 16) + (j + 8)]
        end
        if (i <= M && j + 8 <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i - 1) * 16) + (j + 8)]
        end
        if (i + 8 <= M && j <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i + 7) * 16) + j]
        end
    end
    AMDGPU.sync_workgroup()
    if (i <= 4 && j <= 4)
        if (i + 4 <= M && j + 4 <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i + 3) * 16) + (j + 4)]
        end
        if (i <= M && j + 4 <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i - 1) * 16) + (j + 4)]
        end
        if (i + 4 <= M && j <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i + 3) * 16) + j]
        end
    end
    AMDGPU.sync_workgroup()
    if (i <= 2 && j <= 2)
        if (i + 2 <= M && j + 2 <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i + 1) * 16) + (j + 2)]
        end
        if (i <= M && j + 2 <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i - 1) * 16) + (j + 2)]
        end
        if (i + 2 <= M && j <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i + 1) * 16) + j]
        end
    end
    AMDGPU.sync_workgroup()
    if (i == 1 && j == 1)
        if (i + 1 <= M && j + 1 <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[i * 16 + (j + 1)]
        end
        if (i <= M && j + 1 <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[((i - 1) * 16) + (j + 1)]
        end
        if (i + 1 <= M && j <= N)
            shared_mem[((i - 1) * 16) + j] += shared_mem[i * 16 + j]
        end
        ret[1] = shared_mem[((i - 1) * 16) + j]
    end
    return nothing
end

function dot_amdgpu((M, N)::NTuple{2, Integer}, x, y)
    maxPossibleThreads = 16
    Mthreads = min(M, maxPossibleThreads)
    Nthreads = min(N, maxPossibleThreads)
    Mblocks = ceil(Int, M / Mthreads)
    Nblocks = ceil(Int, N / Nthreads)
    ret = AMDGPU.zeros(Float64, (Mblocks, Nblocks))
    rret = AMDGPU.zeros(Float64, 1)
    @roc groupsize=(Mthreads, Nthreads) gridsize=(
        Mblocks*Mthreads, Nblocks*Nthreads) shmem=16*16*
                                                  sizeof(Float64) dot_amdgpu_kernel(
        (M, N), ret, x, y)
    AMDGPU.@sync @roc groupsize=(Mblocks, Nblocks) gridsize=(Mblocks, Nblocks) shmem=16*
                                                                        16*
                                                                        sizeof(Float64) reduce_kernel(
        (Mblocks, Nblocks), ret, rret)
    return Base.Array(rret)[]
end

push!(JACCBench.dot_comps, dot_amdgpu)
push!(JACCBench.sum_comps, sum_amdgpu)

launch_native_kernel(x...) = nothing

function launch_native(x::Vararg{Any, N}) where {N}
    @roc groupsize=LAUNCH_N launch_native_kernel(x...)
end

synchronize_native() = AMDGPU.synchronize()
