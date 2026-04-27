using LinearAlgebra

# Population-genetics neutrality tests.
#
# Needs:
#   ac  — Matrix{Int32} of shape (2, S)
#          row 1 = ancestral allele counts, row 2 = derived allele counts
#   n   = ac[1,1] + ac[2,1]  (haplotype count, constant across sites)
#   S   = size(ac, 2)          (number of segregating sites)

# ##############################################################################
# Internal helpers
# ##############################################################################


# Σᵢ₌₁ⁿ 1/i  and  Σᵢ₌₁ⁿ 1/i².
# All pop-gen statistics need a1 = H(n-1); call _harmonic(n-1) to get it.
function _harmonic(n::Integer)
    a1 = 0.0; a2 = 0.0
    @inbounds for i in 1:n
        inv_i = 1.0 / i
        a1   += inv_i
        a2   += inv_i * inv_i
    end
    return a1, a2
end

# aₙ(k) = H(k-1) = Σᵢ₌₁^{k-1} 1/i  (Fu 1995 Eq 4 convention)
@inline _fu_an(k::Integer) = _harmonic(k - 1)[1]

# βₙ(i) from Fu (1995) Eq 5
@inline function _fu_Bn(n::Int, i::Int)
    2.0n / ((n - i + 1.0) * (n - i)) * (_fu_an(n + 1) - _fu_an(i)) - 2.0 / (n - i)
end

# σᵢⱼ covariance coefficient for the unfolded SFS (Fu 1995).
# 1 ≤ i, j ≤ n-1. Symmetric: σᵢⱼ = σⱼᵢ.
function _sigma(n::Int, i::Int, j::Int)
    hi = max(i, j); lo = min(i, j)
    if hi == lo
        if 2hi == n
            return 2.0(_fu_an(n) - _fu_an(hi)) / (n - hi) - 1.0 / (hi * hi)
        elseif hi < n / 2.0
            return _fu_Bn(n, hi + 1)
        else
            return _fu_Bn(n, hi) - 1.0 / (hi * hi)
        end
    elseif hi + lo == n
        t1 = (_fu_an(n) - _fu_an(hi)) / (n - hi)
        t2 = (_fu_an(n) - _fu_an(lo)) / (n - lo)
        t3 = (_fu_Bn(n, hi) + _fu_Bn(n, lo + 1)) / 2.0
        return (t1 + t2) - (t3 + 1.0 / (hi * lo))
    elseif hi + lo < n
        return (_fu_Bn(n, hi + 1) - _fu_Bn(n, hi)) / 2.0
    else
        return (_fu_Bn(n, lo) - _fu_Bn(n, lo + 1)) / 2.0 - 1.0 / (hi * lo)
    end
end

# Inner loop shared by achaz_y and achaz_y_star: count sites and accumulate
# k*(n-k) for sites where lo ≤ derived_count ≤ hi.
#
# Fast path for Matrix{Int32}: the (2,S) column-major layout stores each site
# as [ancestral, derived] consecutively.
function _masked_ksum(ac::Matrix{Int32}, lo::Int, hi::Int)
    n    = Int(ac[1, 1] + ac[2, 1])
    n64  = Int64(n)
    lo64 = Int64(lo)
    hi64 = Int64(hi)
    ptr  = reinterpret(Ptr{Int64}, pointer(ac))
    S_int = 0; pi_int = 0
    GC.@preserve ac @inbounds @simd for j in 0:size(ac, 2)-1
        pair   = unsafe_load(ptr, j + 1)   # [ancestral | derived] little-endian
        k      = pair >> 32                 # derived count as Int64
        b      = (k ≥ lo64) & (k ≤ hi64)
        S_int  += Int(b)
        pi_int += (k * (n64 - k)) & -Int64(b)
    end
    S_int, pi_int
end

function _masked_ksum(ac::AbstractMatrix{<:Integer}, lo::Int, hi::Int)
    n = Int(ac[1, 1] + ac[2, 1])
    S_int = 0; pi_int = 0
    @inbounds @simd for j in 1:size(ac, 2)
        k = Int(ac[2, j])
        b = (k ≥ lo) & (k ≤ hi)
        S_int  += Int(b)
        pi_int += (k * (n - k)) & -Int(b)
    end
    S_int, pi_int
end

# Cache (αₙ, βₙ, omega) for achaz_t per (n, decay). omega is cached to avoid
# re-computing exp weights on every call.
const _ACHAZ_T_CACHE = Dict{Tuple{Int,Float64},Tuple{Float64,Float64,Vector{Float64}}}()

function _achaz_t_coeffs(n::Int, decay::Float64)
    key = (n, decay)
    haskey(_ACHAZ_T_CACHE, key) && return _ACHAZ_T_CACHE[key]

    k     = Float64.(1:(n - 1))
    w1    = exp.(-decay .* k)
    omega = w1 ./ sum(w1) .- 1.0 / (n - 1)   # Ωᵢ = w1ᵢ/Σw1 - 1/(n-1); sums to 0

    alpha_n = sum(k .* omega .^ 2)             # αₙ = Σᵢ i·Ωᵢ²

    sig_mat = [_sigma(n, Int(i), Int(j)) for i in 1:(n-1), j in 1:(n-1)]
    v       = k .* omega                        # vᵢ = i·Ωᵢ
    beta_n  = dot(v, sig_mat * v)               # βₙ = vᵀΣv

    _ACHAZ_T_CACHE[key] = (alpha_n, beta_n, omega)
    return alpha_n, beta_n, omega
end

# ##############################################################################
# SFS
# ##############################################################################

# SFS indexing: length-(n+1) vector, sfs[k+1] = number of sites with k derived copies.


"""
    sfs(ac::Matrix{Int32}) -> Vector{Int32}

Site-frequency spectrum from a (2 × S) allele-count matrix.
Returns vector of length n+1; sfs[k+1] = number of sites with k derived copies.
"""
function sfs(ac::Matrix{Int32})
    n = Int(sum(@view ac[:, 1]))
    dac = ac[2, :]
    s = zeros(Int32, n + 1)
    @inbounds for i in eachindex(dac)
        k = dac[i]
        if 0 ≤ k ≤ n
            s[k + 1] += 1
        end
    end
    return s
end

"""
    sfs(dac, n) -> Vector{Int32}

Site-frequency spectrum from a vector of derived allele counts.
"""
function sfs(dac::AbstractVector{<:Integer}, n::Integer)
    n = Int(n)
    n ≤ 0 && (n = maximum(dac))
    s = zeros(Int32, n + 1)
    @inbounds for i in eachindex(dac)
        s[dac[i] + 1] += 1
    end
    return s
end

"""
    cumulative_sfs(sfs_tmp, freqs=true)

Cumulative SFS: entry i holds the sum of polymorphic sites at frequency ≥ i.
"""
function cumulative_sfs(sfs_tmp::Union{Array,SubArray}, freqs::Bool = true)
    n, m = size(sfs_tmp)
    out  = similar(sfs_tmp)
    idx  = ifelse(freqs, 2, 1)
    out[1, idx:end] = sum(sfs_tmp[:, idx:end], dims=1)
    @inbounds @simd for i in 2:n
        app = view(out, i - 1, idx:size(out, 2)) .- view(sfs_tmp, i - 1, idx:size(out, 2))
        if sum(app) > 0.0
            out[i, idx:end] .= app
        else
            out[i, idx:end] .= 0.0
        end
    end
    freqs && (out[:, 1] .= sfs_tmp[:, 1])
    return out
end

function cumulative_vector!(v::Union{SubArray,Vector{T}}) where {T<:Number}
    @inbounds for i in length(v)-1:-1:1
        v[i] += v[i+1]
    end
    return v
end


# ##############################################################################
# θ estimators
# ##############################################################################

"""
    theta_watterson(ac, positions) -> (θ_abs, θ_per_base)

Watterson's estimator θ_W. Returns (absolute, per-base); per-base is NaN if
fewer than 2 positions are provided.
"""
function theta_watterson(ac::AbstractMatrix{<:Integer}, positions::AbstractVector)
    S  = size(ac, 2)
    n  = Int(ac[1, 1] + ac[2, 1])
    a1, _ = _harmonic(n - 1)
    theta_abs = S / a1
    length(positions) < 2 && return theta_abs, NaN
    return theta_abs, theta_abs / (positions[end] - positions[1] + 1)
end

"""
    theta_l(ac, positions=nothing) -> (θ_L, θ_L_per_base)

Fay & Wu's θ_L estimator: Σⱼ derived_j / (n-1). Returns (absolute, per-base);
per-base is NaN when fewer than 2 positions are given.
"""
function theta_l(
    ac::AbstractMatrix{<:Integer},
    positions::Union{AbstractVector,Nothing} = nothing,
)
    n    = Int(ac[1, 1] + ac[2, 1])
    sum_k = 0
    @inbounds @simd for j in 1:size(ac, 2)
        sum_k += Int(ac[2, j])
    end
    tl = Float64(sum_k) / Float64(n - 1)
    if isnothing(positions) || length(positions) < 2
        return tl, NaN
    end
    return tl, tl / (positions[end] - positions[1] + 1)
end

"""
    theta_pi(ac) -> Vector{Float64}

Per-site pairwise diversity (π) from a (2 × S) allele-count matrix.
"""
function theta_pi(ac::AbstractMatrix{<:Integer})
    S       = size(ac, 2)
    n       = Int(ac[1, 1] + ac[2, 1])
    inv_den = 2.0 / (Float64(n) * (n - 1))
    pi      = Vector{Float64}(undef, S)
    @inbounds @simd for j in 1:S
        k     = Int(ac[2, j])
        pi[j] = Float64(k * (n - k)) * inv_den
    end
    return pi
end

# ##############################################################################
# Neutrality tests
# ##############################################################################
"""
    tajima_d(ac, min_sites=3) -> Float64

Tajima's D (Tajima 1989). Returns NaN when S < min_sites.
"""
function tajima_d(ac::AbstractMatrix{<:Integer}, min_sites::Int = 3)
    S = size(ac, 2)
    S < min_sites && return NaN
    n  = Int(ac[1, 1] + ac[2, 1])
    nf = Float64(n)
    a1, a2 = _harmonic(n - 1)

    theta_w = S / a1

    sum_k = 0; sum_k2 = 0
    @inbounds @simd for j in 1:S
        k = Int(ac[2, j])
        sum_k  += k
        sum_k2 += k * k
    end
    pi_val = 2.0 * Float64(sum_k * n - sum_k2) / (nf * (nf - 1.0))

    b1 = (nf + 1.0) / (3.0(nf - 1.0))
    b2 = 2.0(nf^2 + nf + 3.0) / (9.0nf * (nf - 1.0))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (nf + 2.0) / (a1 * nf) + a2 / a1^2
    e1 = c1 / a1
    e2 = c2 / (a1^2 + a2)
    d_stdev = sqrt(e1 * S + e2 * S * (S - 1.0))
    return d_stdev > 0.0 ? (pi_val - theta_w) / d_stdev : NaN
end

"""
    achaz_y(ac) -> Float64

Achaz's Y (Achaz 2008, polarized). Excludes derived singletons ξ₁; requires
ancestral-state polarization. Reference: Appendix B, Eqs B28–B30.
"""
function achaz_y(ac::AbstractMatrix{<:Integer})
    n  = Int(ac[1, 1] + ac[2, 1])
    n < 3 && return NaN
    nf = Float64(n)

    a1, a2 = _harmonic(n - 1)
    a1m1   = a1 - 1.0
    a1m1 ≤ 0.0 && return NaN

    ff     = (nf - 2.0) / (nf * a1m1)
    inv_n  = 1.0 / nf
    inv_n1 = 1.0 / (nf - 1.0)
    inv_n2 = 1.0 / (nf - 2.0)

    # Sum frequencies 2..n-1; fast path uses pair Int64 loads to avoid gather.
    S_int, pi_int = _masked_ksum(ac, 2, n - 1)
    S_int < 1 && return NaN
    S      = Float64(S_int)
    pi_sum = Float64(pi_int)

    pi_hat  = pi_sum / (0.5nf * (nf - 1.0))
    that    = S / a1m1
    that_sq = S * (S - 1.0) / a1m1^2

    # Variance coefficients (Achaz 2008 Appendix B Eqs B28–B30)
    alpha = (
        ff^2 * a1m1
        + ff * (a1 * 4.0(nf + 1.0) * inv_n1^2
                - 2.0 * (nf + 1.0) * (nf + 2.0) * inv_n * inv_n1)
        - a1 * 8.0(nf + 1.0) * inv_n * inv_n1^2
        + (nf^3 + nf^2 + 60.0nf + 12.0) * inv_n^2 * inv_n1 / 3.0
    )
    beta = (
        ff^2 * (a2 + a1 * 4.0 * inv_n1 * inv_n2 - 4.0 * inv_n2)
        + ff * (
            -a1 * 4.0(nf + 2.0) * inv_n * inv_n1 * inv_n2
            - (nf^3 - 3.0nf^2 - 16.0nf + 20.0) * inv_n * inv_n1 * inv_n2
        )
        + a1 * 8.0 * inv_n * inv_n1 * inv_n2
        + 2.0(2.0nf^4 - nf^3 - 17.0nf^2 - 42.0nf + 72.0) * inv_n^2 * inv_n1 * inv_n2 / 9.0
    )

    variance = alpha * that + beta * that_sq
    variance ≤ 0.0 && return NaN
    return (pi_hat - ff * S) / sqrt(variance)
end

"""
    achaz_y_star(ac) -> Float64

Achaz's Y* (Achaz 2008, folded). Excludes minor-allele singletons η₁ = ξ₁ + ξ_{n-1};
no outgroup required. Reference: Appendix B, Eqs B19–B21.
"""
function achaz_y_star(ac::AbstractMatrix{<:Integer})
    n  = Int(ac[1, 1] + ac[2, 1])
    n < 4 && return NaN
    nf = Float64(n)

    a1, a2 = _harmonic(n - 1)
    inv_n1 = 1.0 / (nf - 1.0)
    gamma_n = a1 - nf * inv_n1    # E[S_{-η₁}] / θ
    gamma_n ≤ 0.0 && return NaN

    fstar  = (nf - 3.0) / ((nf - 1.0) * gamma_n)
    inv_n  = 1.0 / nf
    n2     = nf^2

    # α*_n (Achaz 2008 Eq B20)
    alpha_star = (
        fstar^2 * (a1 - nf * inv_n1)
        + fstar * (a1 * 4.0(nf + 1.0) * inv_n1^2 - 2.0(nf + 3.0) * inv_n1)
        - a1 * 8.0(nf + 1.0) * inv_n * inv_n1^2
        + (n2 + nf + 60.0) * inv_n * inv_n1 / 3.0
    )
    # β*_n (Achaz 2008 Eq B21)
    beta_star = (
        fstar^2 * (a2 - (2.0nf - 1.0) * inv_n1^2)
        + fstar * (
            a2 * 8.0 * inv_n1
            - a1 * 4.0 * inv_n * inv_n1
            - (nf * n2 + 12.0n2 - 35.0nf + 18.0) * inv_n * inv_n1^2
        )
        - a2 * 16.0 * inv_n * inv_n1
        + a1 * 8.0 * inv_n^2 * inv_n1
        + 2.0(2.0n2^2 + 110.0n2 - 255.0nf + 126.0) * inv_n^2 * inv_n1^2 / 9.0
    )

    # S_{-η₁} and π_{-η₁}: sites with 2 ≤ derived count ≤ n-2; fast pair loads.
    S_int, pi_int = _masked_ksum(ac, 2, n - 2)
    S_int < 1 && return NaN
    S_excl  = Float64(S_int)
    pi_excl = Float64(pi_int) / (nf * (nf - 1.0) * 0.5)
    that    = S_excl / gamma_n
    that_sq = S_excl * (S_excl - 1.0) / gamma_n^2

    variance = alpha_star * that + beta_star * that_sq
    variance ≤ 0.0 && return NaN
    return (pi_excl - fstar * S_excl) / sqrt(variance)
end

"""
    achaz_t(ac, decay=0.9) -> Float64

Achaz's T_Ω (Achaz 2009, Eq 9). Uses exponential weights ω₁ᵢ = e^{-decay·i}
vs uniform ω₂ᵢ = 1/n. Variance coefficients (αₙ, βₙ) are cached per (n, decay).
"""
function achaz_t(ac::AbstractMatrix{<:Integer}, decay::Float64 = 0.9)
    n  = Int(ac[1, 1] + ac[2, 1])
    n < 3 && return NaN

    alpha_n, beta_n, omega = _achaz_t_coeffs(n, decay)
    a1, a2                 = _harmonic(n - 1)

    # Build unfolded SFS ξᵢ (1-indexed: xi[k] = count at frequency k)
    xi = zeros(Float64, n - 1)
    @inbounds for j in 1:size(ac, 2)
        k = Int(ac[2, j])
        if 1 ≤ k ≤ n - 1
            xi[k] += 1.0
        end
    end

    S = sum(xi)
    S < 1.0 && return NaN

    that     = S / a1
    that_sq  = S * (S - 1.0) / (a1^2 + a2)
    variance = alpha_n * that + beta_n * that_sq
    variance ≤ 0.0 && return NaN

    # num = Σᵢ Ωᵢ · i · ξᵢ  (omega cached; k_arr = 1:n-1)
    num = 0.0
    @inbounds for i in eachindex(omega)
        num += omega[i] * i * xi[i]
    end

    return num / sqrt(variance)
end

"""
    fay_wu_h_norm(ac, positions=nothing) -> (θ_H, H, H_norm)

Fay & Wu's H and its normalized form (Fay & Wu 2000, Zeng 2006).
θ_H is optionally scaled by sequence length when positions are provided.
"""
function fay_wu_h_norm(
    ac::AbstractMatrix{<:Integer},
    positions::Union{AbstractVector,Nothing} = nothing,
)
    S  = size(ac, 2)
    n  = Int(ac[1, 1] + ac[2, 1])
    nf = Float64(n)

    a1, a2 = _harmonic(n - 1)
    bn_h   = a2 + 1.0 / nf^2     # = Σᵢ₌₁ⁿ 1/i²
    theta_w = S / a1

    sum_k = 0; sum_k2 = 0
    @inbounds @simd for j in 1:S
        k = Int(ac[2, j])
        sum_k  += k
        sum_k2 += k * k
    end
    denom   = nf * (nf - 1.0)
    pi_val  = 2.0 * Float64(sum_k * n - sum_k2) / denom
    theta_h = 2.0 * Float64(sum_k2) / denom

    h_raw  = pi_val - theta_h
    var1   = (nf - 2.0) / (6.0(nf - 1.0)) * theta_w
    th_sq  = Float64(S) * (S - 1) / (a1^2 + bn_h)   # Zeng 2006: full Σᵢ₌₁ⁿ 1/i²
    var2   = (
        (18.0nf^2 * (3.0nf + 2.0) * bn_h - (88.0nf^3 + 9.0nf^2 - 13.0nf - 6.0))
        / (9.0nf * (nf - 1.0)^2)
    ) * th_sq
    h_norm = (var1 + var2) > 0.0 ? h_raw / sqrt(var1 + var2) : NaN

    theta_h_out = isnothing(positions) ? theta_h :
                  theta_h / (positions[end] - (positions[1] - 1))
    return theta_h_out, h_raw, h_norm
end

"""
    zeng_e(ac) -> Float64

Zeng's E (Zeng et al. 2006). Contrasts θ_L with θ_W.
"""
function zeng_e(ac::AbstractMatrix{<:Integer})
    S  = size(ac, 2)
    n  = Int(ac[1, 1] + ac[2, 1])
    nf = Float64(n)

    a1, a2  = _harmonic(n - 1)
    theta_w = S / a1

    # θ_L = Σⱼ derived_j / (n-1) = Σₖ k·ξₖ / (n-1)
    sum_k = 0
    @inbounds @simd for j in 1:S
        sum_k += Int(ac[2, j])
    end
    theta_l = Float64(sum_k) / (nf - 1.0)

    theta_sq = Float64(S) * (S - 1) / (a1^2 + a2)
    var1 = (nf / (2.0(nf - 1.0)) - 1.0 / a1) * theta_w
    var2 = (
        a2 / a1^2
        + 2.0(nf / (nf - 1.0))^2 * a2
        - 2.0(nf * a2 - nf + 1.0) / ((nf - 1.0) * a1)
        - (3.0nf + 1.0) / (nf - 1.0)
    ) * theta_sq
    return (theta_l - theta_w) / sqrt(var1 + var2)
end

"""
    fuli_d(ac) -> Float64

Fu & Li's D (polarized). Contrasts θ_W with derived singletons. Requires outgroup.
"""
function fuli_d(ac::AbstractMatrix{<:Integer})
    S  = size(ac, 2)
    n  = Int(ac[1, 1] + ac[2, 1])
    nf = Float64(n)
    an, bn = _harmonic(n - 1)

    ss = Int32(0)
    @inbounds @simd for j in 1:S
        ss += Int32(ac[2, j] == Int32(1))
    end

    cn = nf == 2.0 ? 1.0 : 2.0 * (nf * an - 2.0 * (nf - 1.0)) / ((nf - 1.0) * (nf - 2.0))
    v  = 1.0 + an^2 / (bn + an^2) * (cn - (nf + 1.0) / (nf - 1.0))
    u  = an - 1.0 - v
    return (S - Int(ss) * an) / sqrt(u * S + v * Float64(S)^2)
end

"""
    fuli_f(ac) -> Float64

Fu & Li's F (polarized). Contrasts π with derived singletons. Requires outgroup.
"""
function fuli_f(ac::AbstractMatrix{<:Integer})
    S  = size(ac, 2)
    n  = Int(ac[1, 1] + ac[2, 1])
    nf = Float64(n)
    an, bn = _harmonic(n - 1)
    an1    = an + 1.0 / nf

    ss     = 0; sum_k = 0; sum_k2 = 0
    @inbounds @simd for j in 1:S
        k      = Int(ac[2, j])
        ss    += Int(k == 1)
        sum_k  += k
        sum_k2 += k * k
    end
    pi_val = 2.0 * Float64(sum_k * n - sum_k2) / (nf * (nf - 1.0))

    cn = nf == 2.0 ? 1.0 : 2.0 * (nf * an - 2.0 * (nf - 1.0)) / ((nf - 1.0) * (nf - 2.0))
    v  = (cn + 2.0(nf^2 + nf + 3.0) / (9.0nf * (nf - 1.0)) - 2.0 / (nf - 1.0)) / (an^2 + bn)
    u  = (1.0 + (nf + 1.0) / (3.0(nf - 1.0))
          - 4.0(nf + 1.0) / (nf - 1.0)^2 * (an1 - 2.0nf / (nf + 1.0))) / an - v
    return (pi_val - ss) / sqrt(u * S + v * Float64(S)^2)
end

"""
    fuli_d_star(ac) -> Float64

Fu & Li's D* (unpolarized). Uses folded singletons (η₁ = ξ₁ + ξ_{n-1}).
No outgroup required.
"""
function fuli_d_star(ac::AbstractMatrix{<:Integer})
    S  = size(ac, 2)
    n  = Int(ac[1, 1] + ac[2, 1])
    nf = Float64(n)
    an, bn = _harmonic(n - 1)
    an1    = an + 1.0 / nf

    ss  = Int32(0)
    nm1 = Int32(n - 1)
    @inbounds @simd for j in 1:S
        k = ac[2, j]
        ss += Int32((k == Int32(1)) | (k == nm1))
    end

    cn  = 2.0 * (nf * an - 2.0 * (nf - 1.0)) / ((nf - 1.0) * (nf - 2.0))
    dn  = cn + (nf - 2.0) / (nf - 1.0)^2 +
          2.0 / (nf - 1.0) * (1.5 - (2.0an1 - 3.0) / (nf - 2.0) - 1.0 / nf)
    vds = ((nf / (nf - 1.0))^2 * bn + an^2 * dn -
           2.0nf * an * (an + 1.0) / (nf - 1.0)^2) / (an^2 + bn)
    uds = nf / (nf - 1.0) * (an - nf / (nf - 1.0)) - vds

    return (nf / (nf - 1.0) * S - an * Int(ss)) / sqrt(uds * S + vds * Float64(S)^2)
end

"""
    fuli_f_star(ac) -> Float64

Fu & Li's F* (unpolarized). Contrasts π with folded singletons. No outgroup required.
"""
function fuli_f_star(ac::AbstractMatrix{<:Integer})
    S  = size(ac, 2)
    n  = Int(ac[1, 1] + ac[2, 1])
    nf = Float64(n)
    an, bn = _harmonic(n - 1)
    an1    = an + 1.0 / nf

    ss     = 0; sum_k = 0; sum_k2 = 0
    @inbounds @simd for j in 1:S
        k      = Int(ac[2, j])
        ss    += Int((k == 1) | (k == n - 1))
        sum_k  += k
        sum_k2 += k * k
    end
    pi_val = 2.0 * Float64(sum_k * n - sum_k2) / (nf * (nf - 1.0))

    vfs = (
        (2.0nf^3 + 110.0nf^2 - 255.0nf + 153.0) / (9.0nf^2 * (nf - 1.0))
        + 2.0(nf - 1.0) * an / nf^2
        - 8.0bn / nf
    ) / (an^2 + bn)
    ufs = (
        nf / (nf + 1.0) + (nf + 1.0) / (3.0(nf - 1.0)) - 4.0 / (nf * (nf - 1.0))
        + 2.0(nf + 1.0) / (nf - 1.0)^2 * (an1 - 2.0nf / (nf + 1.0))
    ) / an - vfs

    num = pi_val - (nf - 1.0) / nf * ss
    return num / sqrt(ufs * S + vfs * Float64(S)^2)
end

"""
    ewens_watterson(hap::AbstractMatrix{Bool}) -> (F, K)

Ewens-Watterson sample homozygosity F = Σ(nᵢ/n)² where nᵢ are haplotype counts.
K is the number of distinct haplotypes. Used in the HEW and DHEW joint tests.
"""
function ewens_watterson(hap::AbstractMatrix{Bool})
    n, L = size(hap)
    n == 0 && return (F = NaN, K = 0)
    # Hash each row column-by-column (cache-friendly for column-major BitMatrix)
    row_hashes = zeros(UInt, n)
    @inbounds for j in 1:L
        for i in 1:n
            row_hashes[i] = hash(hap[i, j], row_hashes[i])
        end
    end
    counts = Dict{UInt, Int}()
    sizehint!(counts, n)
    @inbounds for h in row_hashes
        counts[h] = get(counts, h, 0) + 1
    end
    K  = length(counts)
    nf = Float64(n)
    F  = mapreduce(c -> Float64(c)^2, +, values(counts)) / (nf * nf)
    return (F = F, K = K)
end

"""
    zeng_dh(ac, min_sites=3) -> (tajima_d, h_norm)

Zeng et al. (2006, Genetics) DH joint test. Computes Tajima's D and normalized Fay & Wu
H in a single SFS pass. Both return NaN when S < min_sites.
"""
function zeng_dh(ac::AbstractMatrix{<:Integer}, min_sites::Int = 3)
    S = size(ac, 2)
    S < min_sites && return (tajima_d = NaN, h_norm = NaN)
    n  = Int(ac[1, 1] + ac[2, 1])
    nf = Float64(n)
    a1, a2 = _harmonic(n - 1)
    theta_w = S / a1

    sum_k = 0; sum_k2 = 0
    @inbounds @simd for j in 1:S
        k = Int(ac[2, j])
        sum_k  += k
        sum_k2 += k * k
    end
    denom   = nf * (nf - 1.0)
    pi_val  = 2.0 * Float64(sum_k * n - sum_k2) / denom
    theta_h = 2.0 * Float64(sum_k2) / denom

    # Tajima's D
    b1 = (nf + 1.0) / (3.0(nf - 1.0))
    b2 = 2.0(nf^2 + nf + 3.0) / (9.0nf * (nf - 1.0))
    c1 = b1 - 1.0 / a1;  c2 = b2 - (nf + 2.0) / (a1 * nf) + a2 / a1^2
    e1 = c1 / a1;  e2 = c2 / (a1^2 + a2)
    d_std = sqrt(e1 * S + e2 * S * (S - 1.0))
    d = d_std > 0.0 ? (pi_val - theta_w) / d_std : NaN

    # Normalized H (Zeng 2006)
    bn_h  = a2 + 1.0 / nf^2
    h_raw = pi_val - theta_h
    var1  = (nf - 2.0) / (6.0(nf - 1.0)) * theta_w
    th_sq = Float64(S) * (S - 1) / (a1^2 + bn_h)
    var2  = (
        (18.0nf^2 * (3.0nf + 2.0) * bn_h - (88.0nf^3 + 9.0nf^2 - 13.0nf - 6.0))
        / (9.0nf * (nf - 1.0)^2)
    ) * th_sq
    h_norm = (var1 + var2) > 0.0 ? h_raw / sqrt(var1 + var2) : NaN

    return (tajima_d = d, h_norm = h_norm)
end

"""
    zeng_hew(hap, ac) -> (h_norm, ew_F, ew_K)

Zeng et al. (2007, MBE) HEW joint test. Returns normalized Fay & Wu H, Ewens-Watterson
sample homozygosity F, and distinct haplotype count K.
"""
function zeng_hew(hap::AbstractMatrix{Bool}, ac::AbstractMatrix{<:Integer})
    _, _, hn = fay_wu_h_norm(ac)
    F, K = ewens_watterson(hap)
    return (h_norm = hn, ew_F = F, ew_K = K)
end

"""
    zeng_dhew(hap, ac, min_sites=3) -> (tajima_d, h_norm, ew_F, ew_K)

Zeng et al. (2007, MBE) DHEW joint test. Returns Tajima's D and normalized H from a
single SFS pass, plus Ewens-Watterson F and distinct haplotype count K from haplotype data.
"""
function zeng_dhew(hap::AbstractMatrix{Bool}, ac::AbstractMatrix{<:Integer}, min_sites::Int = 3)
    dh = zeng_dh(ac, min_sites)
    F, K = ewens_watterson(hap)
    return (tajima_d = dh.tajima_d, h_norm = dh.h_norm, ew_F = F, ew_K = K)
end

"""
    neutrality_stats(ac, positions) -> NamedTuple

Compute all core SFS neutrality statistics in a single pass over `ac`.
Returns: tajima_d, fay_wu_h, fay_wu_h_norm, zeng_e, pi, theta_w, theta_h, theta_l,
         pi_per_base, theta_w_per_base, theta_h_per_base, theta_l_per_base.
"""
function neutrality_stats(ac::AbstractMatrix{<:Integer}, positions::AbstractVector)
    S = size(ac, 2)
    _nan12 = (
        tajima_d = NaN, fay_wu_h = NaN, fay_wu_h_norm = NaN, zeng_e = NaN,
        pi = NaN, theta_w = NaN, theta_h = NaN, theta_l = NaN,
        pi_per_base = NaN, theta_w_per_base = NaN,
        theta_h_per_base = NaN, theta_l_per_base = NaN,
    )
    S < 3 && return _nan12

    n   = Int(ac[1, 1] + ac[2, 1])
    nf  = Float64(n)
    a1, a2 = _harmonic(n - 1)
    theta_w = S / a1

    sum_k = 0; sum_k2 = 0
    @inbounds @simd for j in 1:S
        k = Int(ac[2, j])
        sum_k  += k
        sum_k2 += k * k
    end
    denom   = nf * (nf - 1.0)
    pi_val  = 2.0 * Float64(sum_k * n - sum_k2) / denom
    theta_h = 2.0 * Float64(sum_k2) / denom
    theta_l = Float64(sum_k) / (nf - 1.0)

    n_bases = Float64(positions[end] - positions[1] + 1)
    th_sq   = Float64(S) * (S - 1) / (a1^2 + a2)

    # Tajima's D
    b1 = (nf + 1.0) / (3.0(nf - 1.0))
    b2 = 2.0(nf^2 + nf + 3.0) / (9.0nf * (nf - 1.0))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (nf + 2.0) / (a1 * nf) + a2 / a1^2
    e1 = c1 / a1;  e2 = c2 / (a1^2 + a2)
    d_std     = sqrt(e1 * S + e2 * S * (S - 1.0))
    tajima_dv = d_std > 0.0 ? (pi_val - theta_w) / d_std : NaN

    # Fay & Wu's H (normalized)
    bn_h   = a2 + 1.0 / nf^2
    h_raw  = pi_val - theta_h
    var1_h = (nf - 2.0) / (6.0(nf - 1.0)) * theta_w
    var2_h = (
        (18.0nf^2 * (3.0nf + 2.0) * bn_h - (88.0nf^3 + 9.0nf^2 - 13.0nf - 6.0))
        / (9.0nf * (nf - 1.0)^2)
    ) * th_sq
    h_norm = (var1_h + var2_h) > 0.0 ? h_raw / sqrt(var1_h + var2_h) : NaN

    # Zeng's E
    var1_ze = (nf / (2.0(nf - 1.0)) - 1.0 / a1) * theta_w
    var2_ze = (
        a2 / a1^2
        + 2.0(nf / (nf - 1.0))^2 * a2
        - 2.0(nf * a2 - nf + 1.0) / ((nf - 1.0) * a1)
        - (3.0nf + 1.0) / (nf - 1.0)
    ) * th_sq
    zeng_ev = (var1_ze + var2_ze) > 0.0 ? (theta_l - theta_w) / sqrt(var1_ze + var2_ze) : NaN

    return (
        tajima_d         = tajima_dv,
        fay_wu_h         = h_raw,
        fay_wu_h_norm    = h_norm,
        zeng_e           = zeng_ev,
        pi               = pi_val,
        theta_w          = theta_w,
        theta_h          = theta_h,
        theta_l          = theta_l,
        pi_per_base      = pi_val / n_bases,
        theta_w_per_base = theta_w / n_bases,
        theta_h_per_base = theta_h / n_bases,
        theta_l_per_base = theta_l / n_bases,
    )
end
