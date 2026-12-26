module BLAS

using JACC

# BLAS function definition
function _axpy(i, alpha, x, y)
    @inbounds x[i] += alpha * y[i]
end

function _dot(i, x, y)
    return @inbounds x[i] * y[i]
end

function _dotc(i, x, y)
    return @inbounds conj(x[i]) * y[i]
end

function _scal(i, alpha, x)
    @inbounds x[i] = alpha * x[i]
end

# Considering real vector as of now
function _asum(i, x)
    return @inbounds abs(x[i])
end

function _swap(i, x, y)
    @inbounds a = x[i]
    @inbounds x[i] = y[i]
    @inbounds y[i] = a
end

function _nrm2(i, x)
    return @inbounds x[i] * x[i]
end

function _iamax(i, x)
    return @inbounds (abs(x[i]), i)
end

# Keep the larger |x|; on a tie keep the smaller index
_iamax_op(a, b) = (a[1] > b[1] || (a[1] == b[1] && a[2] < b[2])) ? a : b

function _copy(i, x, y)
    @inbounds y[i] = x[i]
end

# Considering real vectors for now
function _rot(i, x, y, c, s)
    @inbounds xi = x[i]
    @inbounds x[i] = c * xi + s * y[i]
    @inbounds y[i] = -s * xi + c * y[i]
end

function _rotm(i, x, y, h11, h21, h12, h22)
    @inbounds xi = x[i]
    @inbounds x[i] = h11 * xi + h12 * y[i]
    @inbounds y[i] = h21 * xi + h22 * y[i]
end

# Computing parameters for a modified Givens Rotation. All parameters here are
# real scalars. Returns d1, d2, x1 and param = (flag, h11, h21, h12, h22)
function rotmg(d1, d2, x1, y1)
    gam = 4096.0
    gamsq = gam * gam
    rgamsq = 1 / gamsq
    p2 = d2 * y1
    if d1 < 0
        return 0.0, 0.0, 0.0, (-1.0, 0.0, 0.0, 0.0, 0.0)
    elseif p2 == 0
        return d1, d2, x1, (-2.0, 1.0, 0.0, 0.0, 1.0)
    end
    p1 = d1 * x1
    q2 = p2 * y1
    q1 = p1 * x1
    if abs(q1) > abs(q2)
        flag = 0.0
        h11 = 1.0
        h21 = -y1 / x1
        h12 = p2 / p1
        h22 = 1.0
        u = 1 - h12 * h21
        if u <= 0
            return 0.0, 0.0, 0.0, (-1.0, 0.0, 0.0, 0.0, 0.0)
        end
        d1 = d1 / u
        d2 = d2 / u
        x1 = x1 * u
    elseif q2 < 0
        return 0.0, 0.0, 0.0, (-1.0, 0.0, 0.0, 0.0, 0.0)
    else
        flag = 1.0
        h11 = p1 / p2
        h21 = -1.0
        h12 = 1.0
        h22 = x1 / y1
        u = 1 + h11 * h22
        d1, d2 = d2 / u, d1 / u
        x1 = y1 * u
    end
    # Rescale d1 and d2 to stay in [rgamsq, gamsq]
    while d1 != 0 && (d1 <= rgamsq || d1 >= gamsq)
        flag = -1.0
        g = d1 <= rgamsq ? 1 / gam : gam
        d1 = d1 / (g * g)
        x1 = x1 * g
        h11 = h11 * g
        h12 = h12 * g
    end
    while d2 != 0 && (abs(d2) <= rgamsq || abs(d2) >= gamsq)
        flag = -1.0
        g = abs(d2) <= rgamsq ? 1 / gam : gam
        d2 = d2 / (g * g)
        h21 = h21 * g
        h22 = h22 * g
    end
    return d1, d2, x1, (flag, h11, h21, h12, h22)
end

# Computing parameters for a Givens Rotation. All parameters here are real scalars
function rotg(a, b)
    if abs(b) == 0
        c = 1.0
        s = 0.0
        r = a
        z = s
    elseif abs(a) == 0
        c = 0.0
        s = 1.0
        r = b
        z = 1.0
    else
        r = copysign(sqrt(a * a + b * b), abs(a) > abs(b) ? a : b)
        c = a / r
        s = b / r
        z = s
        if abs(b) >= abs(a)
            z = 1 / c
        end
    end
    a = r
    b = z
    return a, b, c, s
end

# Parallel implementation of the BLAS function
function axpy(n::I, alpha, x, y) where {I <: Integer}
    JACC.parallel_for(n, _axpy, alpha, x, y)
end

function dot(n::I, x, y) where {I <: Integer}
    JACC.parallel_reduce(n, _dot, x, y)
end

# Complex dot product with x conjugated
function dotc(n::I, x, y) where {I <: Integer}
    init = zero(promote_type(eltype(x), eltype(y)))
    JACC.parallel_reduce(n, _dotc, x, y; init = init)
end

function scal(n::I, alpha, x) where {I <: Integer}
    JACC.parallel_for(n, _scal, alpha, x)
end

function asum(n::I, x) where {I <: Integer}
    JACC.parallel_reduce(n, _asum, x)
end

# Returns the 1-based index of the first max |x[i]|, 0 if n < 1
function iamax(n::I, x) where {I <: Integer}
    n < 1 && return 0
    init = (typemin(eltype(x)), typemax(Int))
    return JACC.parallel_reduce(n, _iamax, x; op = _iamax_op, init = init)[2]
end

function swap(n::I, x, y) where {I <: Integer}
    JACC.parallel_for(n, _swap, x, y)
end

function nrm2(n::I, x) where {I <: Integer}
    tmp = JACC.parallel_reduce(n, _nrm2, x)
    return sqrt.(tmp)
    # println(typeof(tmp))
    #JACC.parallel_for(1,_sqrt,tmp)
    # tmp_h = Base.Array(tmp)
    # println(typeof(tmp_h))
    # ttmp=sqrt(tmp_h[1])
    # println(typeof(ttmp))
    # tmp_h[1]=ttmp
    # return tmp_h
end

function copy(n::I, x, y) where {I <: Integer}
    JACC.parallel_for(n, _copy, x, y)
end

function rot(n::I, x, y, c, s) where {I <: Integer}
    JACC.parallel_for(n, _rot, x, y, c, s)
end

# param = (flag, h11, h21, h12, h22) as returned by rotmg
function rotm(n::I, x, y, param) where {I <: Integer}
    flag, h11, h21, h12, h22 = param
    if flag == -2
        return
    elseif flag == 0
        h11 = 1
        h22 = 1
    elseif flag == 1
        h21 = -1
        h12 = 1
    end
    T = eltype(x)
    JACC.parallel_for(n, _rotm, x, y, T(h11), T(h21), T(h12), T(h22))
end

end # module BLAS
