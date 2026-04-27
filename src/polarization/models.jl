using Random
using Optim

@enum PolarizationMethod Parsimony JC Kimura R6

@enum Nuc::UInt8 A = 0 C = 1 G = 2 T = 3 N = 4

base_from_char(c::Char) = c == 'A' || c == 'a' ? A :
                          c == 'C' || c == 'c' ? C :
                          c == 'G' || c == 'g' ? G :
                          c == 'T' || c == 't' ? T : N

base_from_str(s::AbstractString) = isempty(s) ? N : base_from_char(s[1])

base_to_index(b::Nuc) = b == A ? 0 : b == C ? 1 : b == G ? 2 : b == T ? 3 : -1

function base_to_states(bases::Vector{Nuc})
    out = Vector{Int8}(undef, length(bases))
    for i in eachindex(bases)
        b = bases[i]
        out[i] = b == N ? -1 : Int8(b)
    end
    return out
end

function base_to_counts(b::Nuc)
    c = fill(UInt8(0), 4)
    idx = base_to_index(b)
    if idx >= 0
        c[idx+1] = 1
    end
    return c
end

struct ConfigKey
    major::Nuc
    minor::Nuc
    n_major::UInt16
    n_total::UInt16
    outgroups::Tuple{Vararg{Nuc}}
end

Base.:(==)(a::ConfigKey, b::ConfigKey) =
    a.major == b.major && a.minor == b.minor && a.n_major == b.n_major &&
    a.n_total == b.n_total && a.outgroups == b.outgroups

function Base.hash(k::ConfigKey, h::UInt)
    h = hash(k.major, h)
    h = hash(k.minor, h)
    h = hash(k.n_major, h)
    h = hash(k.n_total, h)
    return hash(k.outgroups, h)
end

mutable struct CollectedData
    configs::Dict{ConfigKey,Int}
    n_sites_total::Int
end

CollectedData() = CollectedData(Dict{ConfigKey,Int}(), 0)

function add_site!(c::CollectedData, key::ConfigKey)
    c.configs[key] = get(c.configs, key, 0) + 1
    c.n_sites_total += 1
end

struct ConfigRow
    major::Int16
    minor::Int16
    n_major::UInt16
    n_total::UInt16
    outgroups::Vector{Int8}
    multiplicity::Int
end

struct SubstitutionModelFit
    method::PolarizationMethod
    n_outgroups::Int
    branch_k::Vector{Float32}
    kappa::Union{Nothing,Float32}
    r6_rates::Union{Nothing,NTuple{6,Float32}}
    nll::Float32
    z_hat::Vector{Float32}
end

struct UsfsFit
    n_total::UInt16
    weights_by_minor_count::Vector{Float32}
    expected_derived_counts::Vector{Float32}
    usfs::Vector{Float32}
    ln_l::Float32
end

struct EstPolarization
    swap::Bool
    p_major_anc::Float32
    pt::Vector{Float32}
end

sigmoid(z::Float64) = 1.0 / (1.0 + exp(-z))
logit(p::Float64) = log(p / (1.0 - p))

function z_from_bounded_value(x::Float64, xmin::Float64, xmax::Float64)
    s = (x - xmin) / (xmax - xmin)
    eps = 1e-8
    s = max(eps, min(1.0 - eps, s))
    return logit(s)
end

function dim_params(n_outgroups::Int, method::PolarizationMethod)
    n_branches = 2 * n_outgroups - 1
    if method == JC
        return n_branches
    elseif method == Kimura
        return n_branches + 1
    elseif method == R6
        return n_branches + 5
    else
        return 0
    end
end

function unpack_params(z::Vector{Float64}, n_outgroups::Int, method::PolarizationMethod)
    n_branches = 2 * n_outgroups - 1
    k_min = 1e-4
    k_max = 10.0
    kappa_min = 1e-3
    kappa_max = 10.0

    ks = Vector{Float64}(undef, n_branches)
    for i in 1:n_branches
        s = sigmoid(z[i])
        ks[i] = k_min + (k_max - k_min) * s
    end

    kappa = nothing
    r6_rates = nothing

    if method == Kimura
        s = sigmoid(z[n_branches+1])
        kappa = kappa_min + (kappa_max - kappa_min) * s
    elseif method == R6
        r = zeros(Float64, 6)
        ssum = 0.0
        for i in 1:5
            r[i] = sigmoid(z[n_branches+i])
            ssum += r[i]
        end
        if ssum >= 1.0
            r6_rates = nothing
        else
            r[6] = 1.0 - ssum
            r6_rates = (r[1], r[2], r[3], r[4], r[5], r[6])
        end
    end

    return ks, kappa, r6_rates
end

function build_cache(ks::Vector{Float64}, kappa, r6_rates, method::PolarizationMethod)
    n_branches = length(ks)
    cache = zeros(Float64, n_branches * 16)

    for br in 1:n_branches
        if method == JC
            for b1 in 0:3, b2 in 0:3
                cache[(br-1)*16+b1*4+b2+1] = max(0.0, jc_prob(Int8(b1), Int8(b2), ks[br]))
            end
        elseif method == Kimura
            kap = kappa
            for b1 in 0:3, b2 in 0:3
                cache[(br-1)*16+b1*4+b2+1] = max(0.0, k2_prob(Int8(b1), Int8(b2), ks[br], kap))
            end
        elseif method == R6
            r6 = r6_rates
            pre = r6_precompute(ks[br], r6)
            for b1 in 0:3, b2 in 0:3
                cache[(br-1)*16+b1*4+b2+1] = max(0.0, r6_prob_from_precomp(Int8(b1), Int8(b2), pre))
            end
        end
    end

    return cache
end

function p_branch(cache::Vector{Float64}, branch::Int, a::Int8, b::Int8)
    if a < 0 || b < 0
        return 1.0
    end
    idx = (branch - 1) * 16 + (a * 4) + b + 1
    return cache[idx]
end

function p_config(n_outgroups::Int, focal::Int16, out::Vector{Int8}, cache::Vector{Float64})
    if focal < 0
        return 0.0
    end
    f = Int8(focal)

    if n_outgroups == 1
        return p_branch(cache, 1, f, out[1])
    elseif n_outgroups == 2
        o1 = out[1]
        o2 = out[2]
        tot = 0.0
        for b2 in 0:3
            b2i = Int8(b2)
            tot += p_branch(cache, 1, f, b2i) * p_branch(cache, 2, b2i, o1) * p_branch(cache, 3, b2i, o2)
        end
        return tot
    elseif n_outgroups == 3
        o1 = out[1]
        o2 = out[2]
        o3 = out[3]
        tot = 0.0
        for b2 in 0:3
            b2i = Int8(b2)
            for b4 in 0:3
                b4i = Int8(b4)
                tot += p_branch(cache, 1, f, b2i) *
                       p_branch(cache, 2, b2i, o1) *
                       p_branch(cache, 3, b2i, b4i) *
                       p_branch(cache, 4, b4i, o2) *
                       p_branch(cache, 5, b4i, o3)
            end
        end
        return tot
    else
        return 0.0
    end
end

function jc_prob(b1::Int8, b2::Int8, k::Float64)
    e = exp(-k)
    if b1 == b2
        return e + (1.0 / 6.0) * k * k * e
    else
        return (1.0 / 3.0) * k * e + (1.0 / 9.0) * k * k * e
    end
end

is_transition(b1::Int8, b2::Int8) = (b1 == 0 && b2 == 2) || (b1 == 2 && b2 == 0) || (b1 == 1 && b2 == 3) || (b1 == 3 && b2 == 1)

function k2_prob(b1::Int8, b2::Int8, k::Float64, kappa::Float64)
    e = exp(-k)
    denom = (kappa + 2.0) * (kappa + 2.0)
    if b1 == b2
        return e * (1.0 + 0.5 * k * k * (2.0 + kappa * kappa) / denom)
    elseif is_transition(b1, b2)
        return k * e * (kappa / (kappa + 2.0) + k * (1.0 / denom))
    else
        return k * e * (1.0 / (kappa + 2.0) + k * (kappa / denom))
    end
end

function fit_substitution_model(variant_configs::Vector{ConfigRow}, n_outgroups::Int, method::PolarizationMethod, nrandom::Int, seed::Int)
    method == Parsimony && error("Parsimony has no rate inference.")
    n_outgroups < 1 && error("n_outgroups must be >= 1")

    configs = [v for v in variant_configs if length(v.outgroups) == n_outgroups]
    isempty(configs) && error("No configs after filtering.")

    dim = dim_params(n_outgroups, method)
    n_branches = 2 * n_outgroups - 1

    rng = MersenneTwister(seed)

    best_nll = Inf
    best_z = zeros(Float64, dim)

    k_min = 1e-4
    k_max = 10.0
    kappa_min = 1e-3
    kappa_max = 10.0

    function cost(z)
        ks, kappa, r6_rates = unpack_params(z, n_outgroups, method)
        if method == R6 && r6_rates === nothing
            return 1e300
        end
        cache = build_cache(ks, kappa, r6_rates, method)
        nll = 0.0
        for v in configs
            length(v.outgroups) != n_outgroups && continue
            p_major = p_config(n_outgroups, v.major, v.outgroups, cache)
            if v.n_major == v.n_total
                p_site = p_major
            else
                p_minor = p_config(n_outgroups, v.minor, v.outgroups, cache)
                p_site = 0.5 * (p_major + p_minor)
            end
            p_site = max(p_site, 1e-300)
            nll -= v.multiplicity * log(p_site)
        end
        return nll
    end

    for _ in 1:nrandom
        z0 = zeros(Float64, dim)
        for j in 1:n_branches
            k0 = rand(rng) * 0.2
            k0 = clamp(k0, k_min, k_max)
            z0[j] = z_from_bounded_value(k0, k_min, k_max)
        end
        if method == Kimura
            kap0 = rand(rng) * 10.0
            kap0 = clamp(kap0, kappa_min, kappa_max)
            z0[n_branches+1] = z_from_bounded_value(kap0, kappa_min, kappa_max)
        elseif method == R6
            base = 0.05
            for i in 1:5
                z0[n_branches+i] = logit(base)
            end
        end

        res = optimize(cost, z0, NelderMead(), Optim.Options(iterations=600))
        nll = Optim.minimum(res)
        z_hat = Optim.minimizer(res)
        if nll < best_nll
            best_nll = nll
            best_z = z_hat
        end
    end

    ks, kappa, r6_rates = unpack_params(best_z, n_outgroups, method)

    return SubstitutionModelFit(
        method,
        n_outgroups,
        Float32.(ks),
        kappa === nothing ? nothing : Float32(kappa),
        r6_rates === nothing ? nothing : NTuple{6,Float32}(Float32.(collect(r6_rates))),
        Float32(best_nll),
        Float32.(best_z),
    )
end

# R6 support
function r6_type(b1::Int8, b2::Int8)
    if (b1 == 0 && b2 == 3) || (b1 == 3 && b2 == 0)
        return 1
    elseif (b1 == 0 && b2 == 1) || (b1 == 1 && b2 == 0)
        return 2
    elseif (b1 == 0 && b2 == 2) || (b1 == 2 && b2 == 0)
        return 3
    elseif (b1 == 3 && b2 == 1) || (b1 == 1 && b2 == 3)
        return 4
    elseif (b1 == 3 && b2 == 2) || (b1 == 2 && b2 == 3)
        return 5
    elseif (b1 == 1 && b2 == 2) || (b1 == 2 && b2 == 1)
        return 6
    else
        error("invalid r6 type")
    end
end

lookuprate(b1::Int8, b2::Int8, r6::NTuple{6,Float64}) = r6[r6_type(b1, b2)]

function intfunc(k1::Float64, k2::Float64)
    diff = abs(k1 - k2)
    if diff < 1e-6
        return (k1 * k1 * exp(-k1)) / 2.0
    else
        num = k1 * k2 * exp(-(k2 + k1)) * (exp(k2) - exp(k1) * k2 + (k1 - 1.0) * exp(k1))
        denom = k2 * k2 - 2.0 * k1 * k2 + k1 * k1
        return num / denom
    end
end

function p_for_two_changes(b1::Int8, b2::Int8, r6::NTuple{6,Float64}, k::Float64)
    totk = zeros(Float64, 4)
    for i in Int8(0):Int8(3)
        for j in Int8(0):Int8(3)
            i == j && continue
            y = lookuprate(i, j, r6) * k * 2.0
            totk[Int(i)+1] += y
        end
    end

    totp = 0.0
    for mid in Int8(0):Int8(3)
        if mid == b1 || mid == b2
            continue
        end
        k1 = lookuprate(b1, mid, r6) * k * 2.0
        k1 == 0.0 && continue
        k2 = lookuprate(mid, b2, r6) * k * 2.0
        k2 == 0.0 && continue

        p = intfunc(totk[Int(b1)+1], totk[Int(mid)+1])
        p /= totk[Int(b1)+1] / k1
        p /= totk[Int(mid)+1] / k2
        totp += p
    end

    return totp
end

function compute_poiss_r6_p2_change(r6_ind::Int, r6::NTuple{6,Float64}, k::Float64)
    b1, b2 = r6_ind == 1 ? (Int8(0), Int8(3)) :
             r6_ind == 2 ? (Int8(0), Int8(1)) :
             r6_ind == 3 ? (Int8(0), Int8(2)) :
             r6_ind == 4 ? (Int8(3), Int8(1)) :
             r6_ind == 5 ? (Int8(3), Int8(2)) : (Int8(1), Int8(2))
    p1 = p_for_two_changes(b1, b2, r6, k)
    p2 = p_for_two_changes(b2, b1, r6, k)
    return (p1 + p2) / 4.0
end

function compute_poiss_r6_p2_no_change(k::Float64, r6::NTuple{6,Float64})
    totk = zeros(Float64, 4)
    for i in Int8(0):Int8(3)
        for j in Int8(0):Int8(3)
            i == j && continue
            y = lookuprate(i, j, r6) * k * 2.0
            totk[Int(i)+1] += y
        end
    end

    res = 0.0
    for i in Int8(0):Int8(3)
        totp = 0.0
        for j in Int8(0):Int8(3)
            i == j && continue
            k1 = lookuprate(i, j, r6) * k * 2.0
            k1 == 0.0 && continue
            p = intfunc(totk[Int(i)+1], totk[Int(j)+1])
            p /= totk[Int(i)+1] / k1
            p /= totk[Int(j)+1] / k1
            totp += p
        end
        res += totp
    end

    return res / 4.0
end

function r6_p1_contrib(ind::Int, r::Array{Float64,2}, k::Float64)
    kr6 = r[ind, 1] + r[ind, 2] + r[ind, 3]
    if r[ind, 1] == 0.0
        return 0.0
    end
    p = r[ind, 1] / kr6
    kr6 = kr6 * 2.0 * k
    return exp(-kr6) * kr6 * p
end

function compute_r6_p1(r6_ind::Int, r6::NTuple{6,Float64}, k::Float64)
    r = zeros(Float64, 2, 3)
    r[1, 1] = r6[r6_ind]
    r[2, 1] = r6[r6_ind]

    if r6_ind == 1
        r[1, 2] = r6[2]
        r[1, 3] = r6[3]
        r[2, 2] = r6[4]
        r[2, 3] = r6[5]
    elseif r6_ind == 2
        r[1, 2] = r6[1]
        r[1, 3] = r6[3]
        r[2, 2] = r6[4]
        r[2, 3] = r6[6]
    elseif r6_ind == 3
        r[1, 2] = r6[1]
        r[1, 3] = r6[2]
        r[2, 2] = r6[5]
        r[2, 3] = r6[6]
    elseif r6_ind == 4
        r[1, 2] = r6[1]
        r[1, 3] = r6[5]
        r[2, 2] = r6[2]
        r[2, 3] = r6[6]
    elseif r6_ind == 5
        r[1, 2] = r6[1]
        r[1, 3] = r6[4]
        r[2, 2] = r6[3]
        r[2, 3] = r6[6]
    else
        r[1, 2] = r6[2]
        r[1, 3] = r6[4]
        r[2, 2] = r6[3]
        r[2, 3] = r6[5]
    end

    c0 = r6_p1_contrib(1, r, k)
    c1 = r6_p1_contrib(2, r, k)
    return (c0 + c1) / 4.0
end

struct R6BranchPrecomp
    poiss_mean::Float64
    p2_no_sub::Float64
    p1::NTuple{6,Float64}
    p2::NTuple{6,Float64}
end

function r6_precompute(k::Float64, r6::NTuple{6,Float64})
    poiss_a = exp(-(k * 2.0) * (r6[1] + r6[2] + r6[3]))
    poiss_t = exp(-(k * 2.0) * (r6[1] + r6[4] + r6[5]))
    poiss_c = exp(-(k * 2.0) * (r6[2] + r6[4] + r6[6]))
    poiss_g = exp(-(k * 2.0) * (r6[3] + r6[5] + r6[6]))
    poiss_mean = (poiss_a + poiss_c + poiss_g + poiss_t) / 4.0

    p2_no_sub = compute_poiss_r6_p2_no_change(k, r6)
    p1 = ntuple(t -> compute_r6_p1(t, r6, k), 6)
    p2 = ntuple(t -> compute_poiss_r6_p2_change(t, r6, k), 6)

    return R6BranchPrecomp(poiss_mean, p2_no_sub, p1, p2)
end

function r6_prob_from_precomp(b1::Int8, b2::Int8, pre::R6BranchPrecomp)
    if b1 == b2
        return pre.poiss_mean + pre.p2_no_sub
    else
        t = r6_type(b1, b2)
        return 2.0 * (pre.p1[t] + pre.p2[t])
    end
end

function build_branch_transition_cache(fit::SubstitutionModelFit)
    ks = fit.branch_k
    n_branches = length(ks)
    cache = zeros(Float64, n_branches * 16)

    if fit.method == JC
        for br in 1:n_branches, b1 in 0:3, b2 in 0:3
            k = Float64(ks[br])
            cache[(br-1)*16+b1*4+b2+1] = max(0.0, jc_prob(Int8(b1), Int8(b2), k))
        end
    elseif fit.method == Kimura
        kappa = Float64(fit.kappa)
        for br in 1:n_branches, b1 in 0:3, b2 in 0:3
            k = Float64(ks[br])
            cache[(br-1)*16+b1*4+b2+1] = max(0.0, k2_prob(Int8(b1), Int8(b2), k, kappa))
        end
    elseif fit.method == R6
        r6 = NTuple{6,Float64}(Float64.(collect(fit.r6_rates)))
        for br in 1:n_branches
            k = Float64(ks[br])
            pre = r6_precompute(k, r6)
            for b1 in 0:3, b2 in 0:3
                cache[(br-1)*16+b1*4+b2+1] = max(0.0, r6_prob_from_precomp(Int8(b1), Int8(b2), pre))
            end
        end
    else
        error("Unsupported method for stage 2")
    end

    return cache
end

function fit_usfs_minor_count(variant_configs::Vector{ConfigRow}, n_outgroups::Int, stage1::SubstitutionModelFit; max_iter::Int=100, tol::Float64=1e-10)
    cache = build_branch_transition_cache(stage1)

    n_total = UInt16(first(filter(v -> v.n_total > 0, variant_configs)).n_total)
    n = Int(n_total)
    max_mac = n ÷ 2

    bins = [Vector{Tuple{Float64,Float64,Int,Int}}() for _ in 0:max_mac]
    fixed_sites = Vector{Tuple{Float64,Float64,Int}}()

    for v in variant_configs
        length(v.outgroups) != n_outgroups && continue
        v.n_total == 0 && continue
        if v.minor < 0
            a = Int8(v.major)
            l_a = max(1e-300, p_config(n_outgroups, v.major, v.outgroups, cache))
            sum_other = 0.0
            for b in Int8(0):Int8(3)
                b == a && continue
                sum_other += max(1e-300, p_config(n_outgroups, Int16(b), v.outgroups, cache))
            end
            l_other_mean = max(1e-300, sum_other / 3.0)
            push!(fixed_sites, (l_a, l_other_mean, v.multiplicity))
            continue
        end

        n_tot = Int(v.n_total)
        n_maj = Int(v.n_major)
        n_min = n_tot - n_maj
        c = min(n_min, n_tot - n_min)
        c == 0 && continue
        c > max_mac && continue

        p_major = max(1e-300, p_config(n_outgroups, v.major, v.outgroups, cache))
        p_minor = max(1e-300, p_config(n_outgroups, v.minor, v.outgroups, cache))
        push!(bins[c+1], (p_major, p_minor, v.multiplicity, c))
    end

    weights = fill(Float32(0.5), max_mac + 1)
    expected = fill(Float32(0.0), n + 1)
    ln_l = 0.0

    for c in 1:max_mac
        if isempty(bins[c+1])
            continue
        end
        if 2 * c == n
            weights[c+1] = 0.5f0
            for (p_m, p_n, mult, _) in bins[c+1]
                p_site = 0.5 * (p_m + p_n)
                ln_l += mult * log(p_site)
                expected[c+1] += Float32(mult)
            end
            continue
        end

        w = 0.5
        for _ in 1:max_iter
            num = 0.0
            den = 0.0
            for (p_m, p_n, mult, _) in bins[c+1]
                m = mult
                mix = w * p_m + (1.0 - w) * p_n
                gamma = (w * p_m) / mix
                num += m * gamma
                den += m
            end
            w_new = clamp(num / den, 1e-12, 1.0 - 1e-12)
            if abs(w_new - w) < tol
                w = w_new
                break
            end
            w = w_new
        end

        weights[c+1] = Float32(w)
        for (p_m, p_n, mult, _) in bins[c+1]
            m = mult
            mix = w * p_m + (1.0 - w) * p_n
            gamma = (w * p_m) / mix
            expected[c+1] += Float32(m * gamma)
            expected[n-c+1] += Float32(m * (1.0 - gamma))
            ln_l += m * log(mix)
        end
    end

    for (l_a, l_other_mean, mult) in fixed_sites
        m = mult
        denom = 0.25 * l_a + 0.75 * l_other_mean
        post = (0.25 * l_a) / denom
        expected[1] += Float32(m * post)
        expected[n+1] += Float32(m * (1.0 - post))
        ln_l += m * log(denom)
    end

    total_sum = sum(Float64.(expected))
    usfs = fill(Float32(0.0), n + 1)
    if total_sum > 0.0
        for d in 1:(n+1)
            usfs[d] = Float32(Float64(expected[d]) / total_sum)
        end
    end

    return UsfsFit(n_total, weights, expected, usfs, Float32(ln_l))
end

function post_major_anc_polymorphic(n::Int, c::Int, l_major::Float64, l_minor::Float64, usfs::Vector{Float32})
    pi_major = max(1e-300, usfs[c+1])
    pi_minor = max(1e-300, usfs[n-c+1])
    num = pi_major * l_major
    den = num + pi_minor * l_minor
    return Float32(num / den)
end

function post_major_anc_fixed(n::Int, l_a::Float64, l_other_mean::Float64, usfs::Vector{Float32})
    pi0 = max(1e-300, usfs[1])
    pin = max(1e-300, usfs[n+1])
    num = pi0 * l_a
    den = num + pin * l_other_mean
    return Float32(num / den)
end

function ptree(n_outgroups::Int, focal::Int8, out::Vector{Int8}, cache::Vector{Float64})
    if n_outgroups == 1
        return [1.0]
    elseif n_outgroups == 2
        o1 = out[1]
        o2 = out[2]
        v = zeros(Float64, 4)
        for b2 in 0:3
            b2i = Int8(b2)
            v[b2+1] = p_branch(cache, 1, focal, b2i) * p_branch(cache, 2, b2i, o1) * p_branch(cache, 3, b2i, o2)
        end
        return v
    elseif n_outgroups == 3
        o1 = out[1]
        o2 = out[2]
        o3 = out[3]
        v = zeros(Float64, 16)
        for b2 in 0:3
            b2i = Int8(b2)
            for b4 in 0:3
                b4i = Int8(b4)
                idx = 4 * b2 + b4 + 1
                v[idx] = p_branch(cache, 1, focal, b2i) * p_branch(cache, 2, b2i, o1) * p_branch(cache, 3, b2i, b4i) * p_branch(cache, 4, b4i, o2) * p_branch(cache, 5, b4i, o3)
            end
        end
        return v
    else
        error("ptree for >3 outgroups not implemented")
    end
end

function normalize!(v::Vector{Float64})
    s = sum(v)
    if s > 0.0
        for i in eachindex(v)
            v[i] /= s
        end
    end
end

function posterior_ancestral_per_site(ac::Int, af::Float32, an::Int, ref_allele::String, alt_allele::String, out_bases::Vector{Nuc}, stage1::SubstitutionModelFit, stage2::UsfsFit)
    cache = build_branch_transition_cache(stage1)
    return posterior_ancestral_per_site(ac, af, an, ref_allele, alt_allele, out_bases, cache, stage2)
end

function posterior_ancestral_per_site(ac::Int, af::Float32, an::Int, ref_allele::String, alt_allele::String, out_bases::Vector{Nuc}, cache::Vector{Float64}, stage2::UsfsFit)
    n_outgroups = length(out_bases)
    n = Int(stage2.n_total)

    n_total = UInt16(an)
    n_alt = UInt16(max(ac, 0))
    n_ref = UInt16(n_total - n_alt)

    major, minor, n_major = if n_ref >= n_alt
        (base_from_str(ref_allele), base_from_str(alt_allele), n_ref)
    else
        (base_from_str(alt_allele), base_from_str(ref_allele), n_alt)
    end

    out_states = base_to_states(out_bases)
    minor_state = n_major == n_total ? Int16(-1) : Int16(minor)
    major_state = Int16(major)

    p_major_anc = if minor_state < 0
        a = Int8(major)
        l_a = max(1e-300, p_config(n_outgroups, Int16(a), out_states, cache))
        sum_other = 0.0
        for b in Int8(0):Int8(3)
            b == a && continue
            sum_other += max(1e-300, p_config(n_outgroups, Int16(b), out_states, cache))
        end
        post_major_anc_fixed(n, l_a, max(1e-300, sum_other / 3.0), stage2.usfs)
    else
        n_min = Int(n_total) - Int(n_major)
        c = min(n_min, n - n_min)
        l_m = max(1e-300, p_config(n_outgroups, major_state, out_states, cache))
        l_n = max(1e-300, p_config(n_outgroups, minor_state, out_states, cache))
        post_major_anc_polymorphic(n, c, l_m, l_n, stage2.usfs)
    end

    pt = ptree(n_outgroups, Int8(major_state), out_states, cache)
    normalize!(pt)

    return EstPolarization(p_major_anc < 0.5f0, p_major_anc, Float32.(pt))
end
