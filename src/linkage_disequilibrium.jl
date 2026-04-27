using LinearAlgebra: BLAS

###############################################################################
# omega_max — Kim & Nielsen (2004) (https://doi.org/10.1534/genetics.103.025387)
# For a window of S SNPs split at position l (left has l SNPs, right has S−l):
#
#   ω(l) = mean_within / mean_between
#        = [(sum_L + sum_R) / (C(l,2) + C(S-l,2))] / [sum_LR / (l*(S-l))]
#
# hap_sc[i, s] = (hap[i,s] − p_s) / sqrt(p_s·(1−p_s))  (centered + scaled).
###############################################################################

# Internal: centre+scale haplotypes for a range of sites; record filtered positions.
function _fill_hap_sc_range!(
    hap_sc   :: Matrix{T},
    pos_filt :: Vector{Float64},
    haps     :: BitMatrix,
    pos      :: AbstractVector{<:Real},
    lo       :: Int,
    hi       :: Int,
    n_hap    :: Int,
    min_maf  :: Float64,
) :: Int where T<:AbstractFloat
    S = 0
    @inbounds for site in lo:hi
        cnt = 0
        for i in 1:n_hap
            cnt += haps[i, site]
        end
        p   = cnt / n_hap
        maf = min(p, 1.0 - p)
        maf < min_maf && continue

        S += 1
        pT      = T(p)
        inv_std = T(1.0 / sqrt(p * (1.0 - p)))
        pos_filt[S] = pos[site]
        for i in 1:n_hap
            hap_sc[i, S] = (T(haps[i, site]) - pT) * inv_std
        end
    end
    return S
end

# Internal: build cumr2[a,b] = Σ r²(i,j) for a ≤ i < j ≤ b.
# C is the upper-triangle syrk! result (C[i,j] = Pearson r for i ≤ j).
# Recurrence: cumr2[a,b] = cumr2[a,b-1] + Σ_{i=a}^{b-1} r²(i,b).
function _build_cumr2!(cumr2::Matrix{Float64}, C::AbstractMatrix{T}, S::Int) where T
    @inbounds begin
        cumr2[1, 1] = 0.0
        for b in 2:S
            cumr2[b, b] = 0.0
            sfx = 0.0
            for a in b-1:-1:1
                sfx += Float64(C[a, b])^2      # r²(a, b)
                cumr2[a, b] = cumr2[a, b-1] + sfx
            end
        end
    end
end

# Internal: omega and ZnS from cumr2 for window [lo, hi] (1-based, local indices).
# Zero allocations; O(S) split scan.
function _omega_from_cumr2(
    cumr2    :: Matrix{Float64},
    lo       :: Int,
    hi       :: Int,
    min_snps :: Int,
)::Tuple{Float64, Float64}
    hi < lo      && return (NaN, NaN)
    S = hi - lo + 1
    S < min_snps && return (NaN, NaN)
    S < 3        && return (0.0, 0.0)

    total     = @inbounds cumr2[lo, hi]
    denom_tot = Float64(S) * Float64(S - 1) * 0.5
    zns       = denom_tot > 0.0 ? total / denom_tot : 0.0

    omega_max = 0.0
    @inbounds for l in 3:S-3
        sum_L  = cumr2[lo, lo + l - 1]
        sum_R  = cumr2[lo + l, hi]
        sum_LR = total - sum_L - sum_R
        sum_LR <= 0.0 && continue

        n_L = l; n_R = S - l
        denom_within = Float64(n_L * (n_L - 1) + n_R * (n_R - 1)) * 0.5
        denom_cross  = Float64(n_L * n_R)
        ω = (sum_L + sum_R) / denom_within * denom_cross / sum_LR
        ω > omega_max && (omega_max = ω)
    end

    return (zns, omega_max)
end

# Internal: estimate chunk_snps from memory budget and window SNP density.
function _derive_chunk_snps(
    win_bp      :: Float64,
    pos         :: AbstractVector{<:Real},
    use_float32 :: Bool,
) :: Tuple{Int, Int}
    T       = use_float32 ? Float32 : Float64
    n_sites = length(pos)

    sample_pts = unique(Int[round(Int, x)
                            for x in range(1.0, Float64(n_sites),
                                           length=min(20, n_sites))])
    win_total = 0
    for k in sample_pts
        lo = searchsortedfirst(pos, pos[k] - win_bp)
        hi = searchsortedlast(pos,  pos[k] + win_bp)
        win_total += hi - lo + 1
    end
    win_snps_avg = max(1, Int(ceil(win_total / length(sample_pts))))

    budget         = 0.30 * Sys.free_memory()
    bytes_per_pair = 8 + sizeof(T)      # cumr2 (Float64) + C (T) per pair
    max_chunk      = max(3, Int(floor(sqrt(budget / bytes_per_pair))))

    chunk_snps = min(4 * win_snps_avg, max_chunk)

    chunk_snps <= 2 * win_snps_avg && error(
        "Insufficient free memory for omega_scan with win_bp=$win_bp. " *
        "Estimated $win_snps_avg SNPs per window; need chunk_snps > $(2*win_snps_avg)."
    )

    return chunk_snps, win_snps_avg
end



###############################################################################
# r2_matrix — pairwise r² matrix
###############################################################################

"""
    r2_matrix(haps; min_maf=0.0, use_float32=false) -> Matrix{Float64}

Compute the S×S pairwise r² matrix for `haps`, where S is the number of sites
passing the `min_maf` filter.  Returns a full symmetric matrix with diagonal
entries 1.0.  Returns a 0×0 matrix when no sites pass the filter.

Uses a single `BLAS.syrk!` call on the centred+scaled haplotype matrix.
"""
function r2_matrix(
    haps        :: BitMatrix;
    min_maf     :: Float64 = 0.0,
    use_float32 :: Bool    = false,
) :: Matrix{Float64}
    n_hap, n_sites = size(haps)
    T = use_float32 ? Float32 : Float64

    hap_sc = Matrix{T}(undef, n_hap, n_sites)
    S = 0
    @inbounds for site in 1:n_sites
        cnt = 0
        for i in 1:n_hap
            cnt += haps[i, site]
        end
        p   = cnt / n_hap
        maf = min(p, 1.0 - p)
        maf < min_maf && continue

        S      += 1
        inv_std = T(1.0 / sqrt(p * (1.0 - p)))
        pT      = T(p)
        for i in 1:n_hap
            hap_sc[i, S] = (T(haps[i, site]) - pT) * inv_std
        end
    end

    S == 0 && return Matrix{Float64}(undef, 0, 0)

    H = view(hap_sc, 1:n_hap, 1:S)
    C = Matrix{T}(undef, S, S)
    BLAS.syrk!('U', 'T', T(1.0/n_hap), H, T(0.0), C)

    out = Matrix{Float64}(undef, S, S)
    @inbounds for j in 1:S
        out[j, j] = 1.0
        for i in 1:j-1
            v = Float64(C[i, j])^2
            out[i, j] = v
            out[j, i] = v
        end
    end
    return out
end

###############################################################################
# omega_max/ZnS— single window
###############################################################################
"""
    omega(haps; min_maf=0.0, min_snps=6, use_float32=false) -> (zns, omega_max)

Compute Kelly's ZnS and omega_max (Kim & Nielsen 2004) for all SNPs in `haps`.

`haps` is a `BitMatrix` of shape `(n_hap, n_snps)`.  All columns are treated as a
single window; the split maximising ω over positions 3 ≤ l ≤ S−3 is returned.

r² values are computed via a single `BLAS.syrk!` call on the centred+scaled
haplotype matrix (one level-3 BLAS call vs. S−1 level-2 calls in the scan).

`min_maf=0.0` (no filter) matches the Python reference implementation.  Use
`min_maf=0.05` to reproduce the DiploSHIC convention of excluding rare variants.

Returns `(NaN, NaN)` when fewer than `min_snps` sites pass the MAF filter.
"""
function omega(
    haps        :: BitMatrix;
    min_maf     :: Float64 = 0.0,
    min_snps    :: Int     = 6,
    use_float32 :: Bool    = false,
)::Tuple{Float64, Float64}
    n_hap, n_sites = size(haps)
    T = use_float32 ? Float32 : Float64

    hap_sc = Matrix{T}(undef, n_hap, n_sites)
    S = 0
    @inbounds for site in 1:n_sites
        cnt = 0
        for i in 1:n_hap
            cnt += haps[i, site]
        end
        p   = cnt / n_hap
        maf = min(p, 1.0 - p)
        maf < min_maf && continue

        S      += 1
        inv_std = T(1.0 / sqrt(p * (1.0 - p)))
        pT      = T(p)
        for i in 1:n_hap
            hap_sc[i, S] = (T(haps[i, site]) - pT) * inv_std
        end
    end

    S < min_snps && return (NaN, NaN)
    S < 3        && return (0.0, 0.0)

    H = view(hap_sc, 1:n_hap, 1:S)
    R = Matrix{T}(undef, S, S)
    BLAS.syrk!('U', 'T', T(1.0/n_hap), H, T(0.0), R)

    row_sum = zeros(Float64, S)
    col_sum = zeros(Float64, S)
    total   = 0.0

    @inbounds for j in 1:S
        for i in 1:j-1
            v = Float64(R[i, j])^2
            row_sum[i] += v
            col_sum[j] += v
            total      += v
        end
    end

    denom_tot = Float64(S) * Float64(S - 1) * 0.5
    zns = denom_tot > 0.0 ? total / denom_tot : 0.0

    pre_L = zeros(Float64, S + 1)
    @inbounds for l in 1:S
        pre_L[l + 1] = pre_L[l] + col_sum[l]
    end

    suf_R = zeros(Float64, S + 2)
    @inbounds for m in S:-1:1
        suf_R[m] = suf_R[m + 1] + row_sum[m]
    end

    omega_max = 0.0
    @inbounds for l in 3:S-3
        sum_L  = pre_L[l + 1]
        sum_R  = suf_R[l + 1]
        sum_LR = total - sum_L - sum_R
        sum_LR <= 0.0 && continue

        n_L = l; n_R = S - l
        denom_within = Float64(n_L * (n_L - 1) + n_R * (n_R - 1)) * 0.5
        denom_cross  = Float64(n_L * n_R)
        ω = (sum_L + sum_R) / denom_within * denom_cross / sum_LR
        ω > omega_max && (omega_max = ω)
    end

    return (zns, omega_max)
end

###############################################################################
# omega_scan — sliding-window genome-wide scan on a bp grid
# (following omegaplus to avoid r2 redundant estimations)
###############################################################################

"""
    omega_scan(haps, pos; win_bp=250_000.0, step_bp=1_000.0, min_maf=0.0,
               min_snps=50, use_float32=false)
              -> (omega_max, zns, grid_pos)

Compute omega_max and ZnS on a regular position grid using a ±`win_bp` physical window.

For each grid position (spaced `step_bp` apart from `pos[1]` to `pos[end]`) the
window spans all filtered SNPs within ±`win_bp` bp.  The split maximising ω is found
by the O(S) prefix-sum scan (Kim & Nielsen 2004).

Internally the chromosome is processed in chunks.  For each chunk a cumulative r² sum
`cumr2[a,b]` = Σ r²(i,j) for a≤i<j≤b is built once from a single `BLAS.syrk!` call,
then all grid positions in the chunk's active strip query it in O(1) per split point.
This reduces r² computation from O(G·n_hap·S²) to O(n_chunks·n_hap·S_chunk²).

Run with `-t N` or `JULIA_NUM_THREADS=N` to parallelise the per-grid-point scan within
each chunk.

Returns a NamedTuple `(omega_max, zns, grid_pos)`, each a `Vector{Float64}` of the
same length.  `NaN` for grid positions whose window has fewer than `min_snps` filtered
SNPs.
"""
function omega_scan(
    haps        :: BitMatrix,
    pos         :: AbstractVector{<:Real};
    win_bp      :: Float64 = 250_000.0,
    step_bp     :: Float64 = 1_000.0,
    min_maf     :: Float64 = 0.0,
    min_snps    :: Int     = 50,
    use_float32 :: Bool    = false,
)
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))

    T = use_float32 ? Float32 : Float64

    grid_pos  = collect(pos[1]:step_bp:pos[end])
    n_grid    = length(grid_pos)
    omega_out = fill(NaN, n_grid)
    zns_out   = fill(NaN, n_grid)

    n_grid == 0 && return (omega_max = omega_out, zns = zns_out, grid_pos = grid_pos)

    chunk_snps, win_snps_avg = _derive_chunk_snps(win_bp, pos, use_float32)
    active_size = max(1, chunk_snps - 2 * win_snps_avg)
    n_chunks    = cld(n_sites, active_size)

    hap_sc   = Matrix{T}(undef, n_hap, chunk_snps)
    R_buf    = Matrix{T}(undef, chunk_snps, chunk_snps)
    cumr2    = Matrix{Float64}(undef, chunk_snps, chunk_snps)
    pos_filt = Vector{Float64}(undef, chunk_snps)

    for c in 1:n_chunks
        active_lo_snp = (c - 1) * active_size + 1
        active_hi_snp = min(c * active_size, n_sites)

        ext_lo = searchsortedfirst(pos, pos[active_lo_snp] - win_bp)
        ext_hi = searchsortedlast(pos,  pos[active_hi_snp] + win_bp)
        ext_hi = min(ext_hi, ext_lo + chunk_snps - 1)

        S = _fill_hap_sc_range!(hap_sc, pos_filt, haps, pos,
                                 ext_lo, ext_hi, n_hap, min_maf)
        S < 3 && continue

        H = view(hap_sc, 1:n_hap, 1:S)
        C = view(R_buf,  1:S,     1:S)
        BLAS.syrk!('U', 'T', T(1.0/n_hap), H, T(0.0), C)
        _build_cumr2!(cumr2, C, S)

        g_lo = searchsortedfirst(grid_pos, pos[active_lo_snp])
        g_hi = searchsortedlast(grid_pos,  pos[active_hi_snp])
        g_lo > g_hi && continue

        Threads.@threads :static for g in g_lo:g_hi
            gpos     = @inbounds grid_pos[g]
            lo_local = searchsortedfirst(pos_filt, gpos - win_bp, 1, S, Base.Order.Forward)
            hi_local = searchsortedlast(pos_filt,  gpos + win_bp, 1, S, Base.Order.Forward)
            zns, ω   = _omega_from_cumr2(cumr2, lo_local, hi_local, min_snps)
            @inbounds omega_out[g] = ω
            @inbounds zns_out[g]   = zns
        end
    end

    return (omega_max = omega_out, zns = zns_out, grid_pos = grid_pos)
end
