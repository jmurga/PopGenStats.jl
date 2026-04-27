using Chairmarks,Printf,PopGenStats,PythonCall
import PopGenStats:_harmonic
@time hap,pos,cm=read_vcf("data/yri_chr1_polarized_giab.vcf.gz");
fs = pyimport("flexsweep")
np = pyimport("numpy")
ac = get_allele_counts(hap)
_ac = np.asarray(permutedims(ac))
_pos = np.asarray(pos)


"""
    neutrality_stats_ultra(ac, positions) -> NamedTuple

Maximum-performance version. Uses algebraic reduction and 
pure integer arithmetic inside the SIMD loop.
"""
function neutrality_stats_ultra(ac::AbstractMatrix{<:Integer}, positions::AbstractVector)
    S = size(ac, 2)
    
    _nan9 = (
        tajima_d = NaN, fay_wu_h = NaN, fay_wu_h_norm = NaN, zeng_e = NaN,
        pi = NaN, theta_w = NaN, theta_h = NaN,
        pi_per_base = NaN, theta_w_per_base = NaN,
    )
    S < 3 && return _nan9

    n = Int(ac[1, 1] + ac[2, 1])
    
    # 1. Pure Integer Accumulators
    # We only need two numbers to calculate everything!
    sum_k  = 0  # Sum of k
    sum_k2 = 0  # Sum of k^2
    
    # Ultra-lean SIMD loop
    @inbounds @simd for j in 1:S
        k = Int(ac[2, j]) # Int casts to Int64, preventing overflow safely
        sum_k  += k
        sum_k2 += k * k
    end

    # 2. Convert to Float and apply algebra ONCE outside the loop
    nf = Float64(n)
    sum_pi = Float64(sum_k * n - sum_k2) # algebraically identical to sum(k * (n - k))
    sum_th = Float64(sum_k2)
    sum_tl = Float64(sum_k)

    # 3. Post-loop math (Identical to previous)
    a1, a2 = _harmonic(n - 1)
    denom  = nf * (nf - 1.0)
    
    pi_val  = (2.0 * sum_pi) / denom
    theta_h = (2.0 * sum_th) / denom
    theta_l = sum_tl / (nf - 1.0)
    theta_w = S / a1

    n_bases = Float64(positions[end] - positions[1] + 1)
    th_sq   = Float64(S) * (S - 1) / (a1^2 + a2)

    # Tajima's D
    b1 = (nf + 1.0) / (3.0 * (nf - 1.0))
    b2 = 2.0 * (nf^2 + nf + 3.0) / (9.0 * nf * (nf - 1.0))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (nf + 2.0) / (a1 * nf) + a2 / (a1^2)
    e1 = c1 / a1; e2 = c2 / (a1^2 + a2)
    d_std = sqrt(e1 * S + e2 * S * (S - 1.0))
    tajima_dv = d_std > 0.0 ? (pi_val - theta_w) / d_std : NaN

    # Fay & Wu's H (normalized)
    bn_h   = a2 + 1.0 / (nf^2)
    h_raw  = pi_val - theta_h
    var1_h = (nf - 2.0) / (6.0 * (nf - 1.0)) * theta_w
    var2_h = (
        (18.0 * nf^2 * (3.0 * nf + 2.0) * bn_h - (88.0 * nf^3 + 9.0 * nf^2 - 13.0 * nf - 6.0)) 
        / (9.0 * nf * (nf - 1.0)^2)
    ) * th_sq
    h_norm = (var1_h + var2_h) > 0.0 ? h_raw / sqrt(var1_h + var2_h) : NaN

    # Zeng's E
    var1_ze = (nf / (2.0 * (nf - 1.0)) - 1.0 / a1) * theta_w
    var2_ze = (
        a2 / (a1^2) 
        + 2.0 * (nf / (nf - 1.0))^2 * a2 
        - 2.0 * (nf * a2 - nf + 1.0) / ((nf - 1.0) * a1) 
        - (3.0 * nf + 1.0) / (nf - 1.0)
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
        pi_per_base      = pi_val / n_bases,
        theta_w_per_base = theta_w / n_bases,
    )
end

"""
    neutrality_stats_1d(dac, n, positions) -> NamedTuple

The 'Turbo' version: Uses a contiguous 1D Vector of derived allele counts.
Inner loop is reduced to the absolute minimum: two integer additions 
and one multiplication with perfect linear memory access.
"""
function neutrality_stats_1d(dac::AbstractVector{<:Integer}, n::Integer, positions::AbstractVector)
    S = length(dac)
    
    # Pre-allocated NaN return for edge cases
    _nan9 = (
        tajima_d = NaN, fay_wu_h = NaN, fay_wu_h_norm = NaN, zeng_e = NaN,
        pi = NaN, theta_w = NaN, theta_h = NaN,
        pi_per_base = NaN, theta_w_per_base = NaN,
    )
    S < 3 && return _nan9

    # 1. Pure Integer Accumulators
    # No branching or float conversion inside the loop
    sum_k  = 0
    sum_k2 = 0
    
    # This is the 'Endgame' loop: Perfect for SIMD and Linear Prefetching
    @inbounds @simd for k_val in dac
        k = Int(k_val)
        sum_k  += k
        sum_k2 += k * k
    end

    # 2. Algebraic Reduction (Calculate sums of k*(n-k) outside the loop)
    nf = Float64(n)
    sum_pi = Float64(sum_k * n - sum_k2) 
    sum_th = Float64(sum_k2)
    sum_tl = Float64(sum_k)

    # 3. Normalization and Statistics
    a1, a2 = _harmonic(n - 1)
    denom  = nf * (nf - 1.0)
    
    pi_val  = (2.0 * sum_pi) / denom
    theta_h = (2.0 * sum_th) / denom
    theta_l = sum_tl / (nf - 1.0)
    theta_w = S / a1

    n_bases = Float64(positions[end] - positions[1] + 1)
    th_sq   = Float64(S) * (S - 1) / (a1^2 + a2)

    # --- Tajima's D ---
    b1 = (nf + 1.0) / (3.0 * (nf - 1.0))
    b2 = 2.0 * (nf^2 + nf + 3.0) / (9.0 * nf * (nf - 1.0))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (nf + 2.0) / (a1 * nf) + a2 / (a1^2)
    e1 = c1 / a1; e2 = c2 / (a1^2 + a2)
    d_std = sqrt(e1 * S + e2 * S * (S - 1.0))
    tajima_dv = d_std > 0.0 ? (pi_val - theta_w) / d_std : NaN

    # --- Fay & Wu's H ---
    bn_h   = a2 + 1.0 / (nf^2)
    h_raw  = pi_val - theta_h
    var1_h = (nf - 2.0) / (6.0 * (nf - 1.0)) * theta_w
    var2_h = (
        (18.0 * nf^2 * (3.0 * nf + 2.0) * bn_h - (88.0 * nf^3 + 9.0 * nf^2 - 13.0 * nf - 6.0)) 
        / (9.0 * nf * (nf - 1.0)^2)
    ) * th_sq
    h_norm = (var1_h + var2_h) > 0.0 ? h_raw / sqrt(var1_h + var2_h) : NaN

    # --- Zeng's E ---
    var1_ze = (nf / (2.0 * (nf - 1.0)) - 1.0 / a1) * theta_w
    var2_ze = (
        a2 / (a1^2) 
        + 2.0 * (nf / (nf - 1.0))^2 * a2 
        - 2.0 * (nf * a2 - nf + 1.0) / ((nf - 1.0) * a1) 
        - (3.0 * nf + 1.0) / (nf - 1.0)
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
        pi_per_base      = pi_val / n_bases,
        theta_w_per_base = theta_w / n_bases,
    )
end

# Helper to format raw seconds into a human-readable string
function pretty_time(t::Real)
    if t < 1e-6
        return @sprintf("%7.2f ns", t * 1e9)
    elseif t < 1e-3
        return @sprintf("%7.2f μs", t * 1e6)
    elseif t < 1
        return @sprintf("%7.2f ms", t * 1000)
    else
        return @sprintf("%7.2f s ", t)
    end
end

function run_comparison(ac, pos, py_func, sizes)
    total_cols = size(ac, 2)
    
    # 1. Fixed Header: Added a column for the second factor (Speedup of Fast vs Py)
    println(@sprintf("%-10s | %-12s | %-12s | %-12s | %-10s | %-10s", 
                     "Size", "Julia", "Jl Fast", "Python", "Factor 1", "Factor 2"))
    println("-"^80)
    dac = ac[2,:]
    for i in sizes
        current_i = min(i, total_cols)
        
        # Prepare views
        ac_v  = view(ac, :, 1:current_i)
        dac_v  = view(dac, 1:current_i)
        pos_v = view(pos, 1:current_i)
        
        # Python slicing
        _ac_v  = _ac[0:current_i]
        _pos_v = _pos[0:current_i]

        # 2. Benchmarking all three
        res_jl   = @b neutrality_stats($ac_v, $pos_v)
        res_jl_f = @b neutrality_stats_1d($dac_v, 216, $pos_v)
        res_py   = @b $py_func($_ac_v, $_pos_v)

        # 3. Extract median times
        t_jl_1 = res_jl.time
        t_jl_2 = res_jl_f.time
        t_py   = res_py.time
        
        # Factor 1: Py / Julia Original
        # Factor 2: Py / Julia Fast
        ratio_1 = t_py / t_jl_1
        ratio_2 = t_py / t_jl_2

        # 4. Corrected @printf (using the right variable names)
        @printf("%-10d | %-12s | %-12s | %-12s | %-10.2fx | %-10.2fx\n", 
                current_i, 
                pretty_time(t_jl_1), 
                pretty_time(t_jl_2), 
                pretty_time(t_py), 
                ratio_1,
                ratio_2)
    end
end

function _ind_row(ci, res_jl, res_py)
    @printf("%-10d | %-12s | %-12s | %-10.2fx\n", ci,
            pretty_time(res_jl.time), pretty_time(res_py.time),
            res_py.time / res_jl.time)
end
_ind_header() = begin
    println(@sprintf("%-10s | %-12s | %-12s | %-10s", "Size", "Julia", "Python", "Speedup"))
    println("-"^50)
end

function run_individual_comparison(ac, pos, fs, sizes)
    total_cols = size(ac, 2)
    _ac  = np.asarray(permutedims(ac))
    _pos = np.asarray(pos)

    println("\n── tajima_d ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); _ac_v = _ac[0:ci]
        _ind_row(ci, @b(tajima_d($ac_v)), @b(fs.fv.tajima_d($_ac_v)))
    end

    println("\n── fay_wu_h_norm ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); pos_v = view(pos, 1:ci)
        _ac_v = _ac[0:ci]; _pos_v = _pos[0:ci]
        _ind_row(ci, @b(fay_wu_h_norm($ac_v, $pos_v)), @b(fs.fv.fay_wu_h_norm($_ac_v, $_pos_v)))
    end

    println("\n── zeng_e ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); _ac_v = _ac[0:ci]
        _ind_row(ci, @b(zeng_e($ac_v)), @b(fs.fv.zeng_e($_ac_v)))
    end

    println("\n── theta_watterson ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); pos_v = view(pos, 1:ci)
        _ac_v = _ac[0:ci]; _pos_v = _pos[0:ci]
        _ind_row(ci, @b(theta_watterson($ac_v, $pos_v)), @b(fs.fv.theta_watterson($_ac_v, $_pos_v)))
    end

    println("\n── fuli_d ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); pos_v = view(pos, 1:ci)
        _ac_v = _ac[0:ci]; _pos_v = _pos[0:ci]
        _ind_row(ci, @b(fuli_d($ac_v)), @b(fs.fv.fuli_d($_ac_v)))
    end

    println("\n── fuli_f ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); pos_v = view(pos, 1:ci)
        _ac_v = _ac[0:ci]; _pos_v = _pos[0:ci]
        _ind_row(ci, @b(fuli_f($ac_v)), @b(fs.fv.fuli_f($_ac_v)))
    end

    println("\n── fuli_f_star ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); pos_v = view(pos, 1:ci)
        _ac_v = _ac[0:ci]; _pos_v = _pos[0:ci]
        _ind_row(ci, @b(fuli_f_star($ac_v)), @b(fs.fv.fuli_f_star($_ac_v)))
    end
    println("\n── fuli_d_star ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); pos_v = view(pos, 1:ci)
        _ac_v = _ac[0:ci]; _pos_v = _pos[0:ci]
        _ind_row(ci, @b(fuli_d_star($ac_v)), @b(fs.fv.fuli_d_star($_ac_v)))
    end



    println("\n── achaz_y ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); pos_v = view(pos, 1:ci)
        _ac_v = _ac[0:ci]; _pos_v = _pos[0:ci]
        _ind_row(ci, @b(achaz_y($ac_v)), @b(fs.fv.achaz_y($_ac_v)))
    end

    println("\n── achaz_y_star ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); pos_v = view(pos, 1:ci)
        _ac_v = _ac[0:ci]; _pos_v = _pos[0:ci]
        _ind_row(ci, @b(achaz_y_star($ac_v)), @b(fs.fv.achaz_y_star($_ac_v)))
    end

   println("\n── neutrality_stats ──"); _ind_header()
    for i in sizes
        ci = min(i, total_cols)
        ac_v = view(ac, :, 1:ci); pos_v = view(pos, 1:ci)
        _ac_v = _ac[0:ci]; _pos_v = _pos[0:ci]
        _ind_row(ci, @b(neutrality_stats($ac_v,$pos_v)), @b(fs.fv.neutrality_stats($_ac_v,$_pos_v)))
    end
end

# Usage:
sizes = [100, 1000, 10000, 100000, 1250000]
run_comparison(ac, pos, fs.fv.neutrality_stats, unique(sizes))
println()
run_individual_comparison(ac, pos, fs, unique(sizes))
