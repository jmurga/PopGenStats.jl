using DataFrames

# Frequency-based sweep-detection statistics: DIND, hapDAF-o/s, S-ratio, high_freq, low_freq.
#
# Reference: Lauterbur et al. (2023) (https://doi.org/10.1093/molbev/msad139; Flex-Sweep)
# Python reference: flexsweep.fv module
#
# ── Input conventions (Julia vs Python) ─────────────────────────────────────
#
#  Julia                          Python (flexsweep)
#  ─────────────────────────────  ─────────────────────────────────────────
#  hap :: BitMatrix (n_hap×n_snps)  hap :: ndarray  (n_snps×n_samples)
#  ac  :: Matrix{Int32}(2×n_snps)   ac  :: ndarray  (n_snps×2) [anc, der]
#       row 1 = ancestral count          col 0 = ancestral, col 1 = derived
#       row 2 = derived count
#  pos :: AbstractVector{<:Real}    rec_map[:, -2]  (physical-bp column)
#
# All per-site statistics follow the partition-frequency approach:
#   f_d[k] — derived-allele frequency at neighbor k among haplotypes that
#             carry the *derived* allele at the focal SNP
#   f_a[k] — derived-allele frequency at neighbor k among haplotypes that
#             carry the *ancestral* allele at the focal SNP
#   f_tot[k] — genome-wide derived-allele frequency at neighbor k

##############################################################################
# Core kernel
##############################################################################
"""
    fast_sq_freq_pairs(hap, ac, pos;
                       min_focal_freq=0.25, max_focal_freq=0.95,
                       window_size=50_000)
    -> (sq_freqs, info, snp_indices)

Compute derived-background and ancestral-background partition frequencies for
all neighbor SNPs of every focal SNP in `hap`.

A focal SNP is any site whose derived-allele frequency falls in
`[min_focal_freq, max_focal_freq]`.  For each focal SNP the symmetric window
`[pos_focal - window_size/2,  pos_focal + window_size/2]` is searched for
neighboring sites; the focal site itself is excluded from its own window.

## Returns

- `sq_freqs :: Vector{Matrix{Float64}}` — length `n_focal`.  Each entry is an
  `(n_neighbors × 3)` matrix with columns:
    1. `f_d`   — derived frequency **on the derived haplotype background**
    2. `f_a`   — derived frequency **on the ancestral haplotype background**
    3. `f_tot` — genome-wide derived frequency at the neighbor site
  Focal SNPs with no neighbors within the window get a `(0×3)` matrix.

- `info :: Matrix{Float64}` — `(n_focal × 4)` with columns:
    1. focal position (same units as `pos`)
    2. focal derived-allele frequency
    3. focal derived haplotype count
    4. focal ancestral haplotype count

- `snp_indices :: Vector{Vector{Int}}` — 1-based column indices of neighbor
  SNPs in `hap`, one `Vector{Int}` per focal SNP.

## Performance

`hap` (BitMatrix) is converted once to `Matrix{UInt8}` before the focal loop.
The inner overlap integral `Σₘ hap[focal,m] ⊙ hap[k,m]` uses a `UInt8 &
UInt8` SIMD loop (≈32 elements/cycle on AVX2 without any heap allocation).
Total derived count `sum_k` at each neighbor is read from `ac[2, k]` in O(1),
saving one O(n_hap) scan compared with recomputing it from the haplotype matrix.
"""
function fast_sq_freq_pairs(
    hap            :: BitMatrix,
    ac             :: Matrix{Int32},
    pos            :: AbstractVector{<:Real};
    min_focal_freq :: Float64 = 0.25,
    max_focal_freq :: Float64 = 0.95,
    window_size    :: Real    = 50_000,
)
    n_snps = size(ac, 2)
    n_hap  = size(hap, 1)
    half_w = Float64(window_size) * 0.5

    # single pass: per-site frequency + focal-index collection ─────────────
    freqs         = Vector{Float64}(undef, n_snps)
    focal_indices = Vector{Int}(undef, n_snps)
    n_focal       = 0
    @inbounds for i in 1:n_snps
        f = ac[2, i] / (ac[1, i] + ac[2, i])
        freqs[i] = f
        if min_focal_freq ≤ f ≤ max_focal_freq
            n_focal += 1
            focal_indices[n_focal] = i
        end
    end
    resize!(focal_indices, n_focal)

    # preallocate output containers
    sq_freqs    = Vector{Matrix{Float64}}(undef, n_focal)
    snp_indices = Vector{Vector{Int}}(undef, n_focal)
    info        = Matrix{Float64}(undef, n_focal, 4)

    n_focal == 0 && return sq_freqs, info, snp_indices

    # Convert BitMatrix to UInt8 once.  Column j of hap8 is contiguous in
    # memory (column-major), so the SIMD inner loop has unit stride.
    hap8 = Matrix{UInt8}(hap)   # (n_hap × n_snps)

    # main loop: one iteration per focal SNP
    @inbounds for j in 1:n_focal
        fi     = focal_indices[j]
        center = Float64(pos[fi])
        fd_cnt = Int(ac[2, fi])   # focal derived haplotype count
        fa_cnt = Int(ac[1, fi])   # focal ancestral haplotype count

        # binary-search window bounds (both inclusive)
        x_l = searchsortedfirst(pos, center - half_w)
        y_r = searchsortedlast(pos,  center + half_w)

        # record focal metadata
        info[j, 1] = center
        info[j, 2] = freqs[fi]
        info[j, 3] = Float64(fd_cnt)
        info[j, 4] = Float64(fa_cnt)

        # left/right neighbour ranges (focal excluded)
        y_l   = fi - 1
        x_r   = fi + 1
        len_l = max(0, y_l - x_l + 1)
        len_r = max(0, y_r - x_r + 1)
        total = len_l + len_r

        if total == 0
            sq_freqs[j]    = Matrix{Float64}(undef, 0, 3)
            snp_indices[j] = Int[]
            continue
        end

        out     = Matrix{Float64}(undef, total, 3)
        idx_out = Vector{Int}(undef, total)

        inv_d = fd_cnt > 0 ? 1.0 / fd_cnt : 0.0
        inv_a = fa_cnt > 0 ? 1.0 / fa_cnt : 0.0

        focal_col = @view hap8[:, fi]   # contiguous UInt8 column

        out_k = 0

        # left window: fi-1 down to x_l (mirrors Python's reverse traversal)
        for k in y_l:-1:x_l
            nb_col    = @view hap8[:, k]
            overlap_d = 0
            @simd for m in 1:n_hap
                overlap_d += focal_col[m] & nb_col[m]
            end
            out_k += 1
            out[out_k, 1] = overlap_d * inv_d
            out[out_k, 2] = (Int(ac[2, k]) - overlap_d) * inv_a
            out[out_k, 3] = freqs[k]
            idx_out[out_k] = k
        end

        # right window: fi+1 up to y_r
        for k in x_r:y_r
            nb_col    = @view hap8[:, k]
            overlap_d = 0
            @simd for m in 1:n_hap
                overlap_d += focal_col[m] & nb_col[m]
            end
            out_k += 1
            out[out_k, 1] = overlap_d * inv_d
            out[out_k, 2] = (Int(ac[2, k]) - overlap_d) * inv_a
            out[out_k, 3] = freqs[k]
            idx_out[out_k] = k
        end

        sq_freqs[j]    = out
        snp_indices[j] = idx_out
    end

    return sq_freqs, info, snp_indices
end

"""
    _s_ratio_from_pairs(sq_freqs) -> Vector{Float64}

S-ratio for each focal SNP.

For each focal site, counts neighbor SNPs with intermediate derived-background
frequency (`0 < f_d < 1`) as `n_d` and intermediate ancestral-background
frequency (`0 < f_a < 1`) as `n_a`.

    S-ratio = (n_total + n_a) / (n_total + n_d)

Adding `n_total` to both numerator and denominator avoids blow-up when `n_d = 0`
(equivalent to adding 1 to a ratio of counts, as in the Python reference).
Focal sites with no neighbors return `NaN`.
"""
function _s_ratio_from_pairs(sq_freqs::Vector{Matrix{Float64}})
    n      = length(sq_freqs)
    result = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        v = sq_freqs[i]
        if size(v, 1) == 0
            result[i] = NaN
            continue
        end
        n_total = size(v, 1)
        n_d = 0; n_a = 0
        for k in 1:n_total
            n_d += (v[k, 1] > 1e-7) & (v[k, 1] < 1.0)
            n_a += (v[k, 2] > 1e-7) & (v[k, 2] < 1.0)
        end
        result[i] = (n_total + n_a) / (n_total + n_d)
    end
    return result
end

"""
    _hapdaf_from_pairs(sq_freqs, max_ancest_freq, max_tot_freq) -> Vector{Float64}

hapDAF (haplotype-based derived allele frequency) for each focal SNP.

Filters neighbor SNPs to those satisfying
`f_d > f_a  &&  f_a ≤ max_ancest_freq  &&  f_tot ≥ min_tot_freq`
then computes the mean of `f_d² - f_a²` over passing neighbors.

Called twice by `run_fs_stats`:
- hapDAF-o: `max_ancest_freq=0.25`, `min_tot_freq=0.25`
- hapDAF-s: `max_ancest_freq=0.10`, `min_tot_freq=0.10` (more stringent)

Returns `NaN` for focal sites with no qualifying neighbors.
"""
function _hapdaf_from_pairs(
    sq_freqs       :: Vector{Matrix{Float64}},
    max_ancest_freq :: Float64,
    min_tot_freq    :: Float64,
)
    n      = length(sq_freqs)
    result = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        v = sq_freqs[i]
        if size(v, 1) == 0
            result[i] = NaN
            continue
        end
        num = 0.0; cnt = 0
        for k in 1:size(v, 1)
            fd, fa, ft = v[k, 1], v[k, 2], v[k, 3]
            if fd > fa && fa ≤ max_ancest_freq && ft ≥ min_tot_freq
                num += fd * fd - fa * fa
                cnt += 1
            end
        end
        result[i] = cnt > 0 ? num / cnt : NaN
    end
    return result
end

"""
    _dind_high_low_from_pairs(sq_freqs, info, max_ancest_freq, min_tot_freq)
        -> (dind, high_freq, low_freq)

DIND, high_freq, and low_freq for each focal SNP.

**DIND** (Derived Intra-allelic Nucleotide Diversity):
Each neighbor's contribution is the expected heterozygosity on its partition:

    f_d2[k] = f_d[k] · (1 − f_d[k]) · n_d / (n_d − 1)
    f_a2[k] = f_a[k] · (1 − f_a[k]) · n_a / (n_a − 1 + 0.001)

    DIND = Σ f_a2  /  (Σ f_d2 + 0.001)

where `n_d` and `n_a` are the focal derived and ancestral haplotype counts.
A small constant (0.001) in the denominator prevents division-by-zero.

**high_freq**: mean squared derived-background frequency for neighbors with
`f_d > max_ancest_freq` (and `f_tot ≥ min_tot_freq`).

**low_freq**: mean squared complement `(1 − f_d)²` for the *same* neighbors.

> Note: both `high_freq` and `low_freq` use the mask `f_d > max_ancest_freq`,
> matching the behaviour of `dind_high_low_from_pairs` in the Python reference.
> The standalone `dind_high_low` Python function uses `f_d < max_ancest_freq`
> for `low_freq`; the discrepancy is a known artifact in the reference code.

Returns `NaN` for DIND when the focal window is empty; `0.0` for high/low_freq.
"""
function _dind_high_low_from_pairs(
    sq_freqs        :: Vector{Matrix{Float64}},
    info            :: Matrix{Float64},
    max_ancest_freq :: Float64,
    min_tot_freq    :: Float64,
)
    n        = length(sq_freqs)
    dind     = Vector{Float64}(undef, n)
    high_f   = Vector{Float64}(undef, n)
    low_f    = Vector{Float64}(undef, n)

    @inbounds for i in 1:n
        v      = sq_freqs[i]
        fd_cnt = info[i, 3]
        fa_cnt = info[i, 4]

        if size(v, 1) == 0
            dind[i]   = NaN
            high_f[i] = 0.0
            low_f[i]  = 0.0
            continue
        end

        # heterozygosity multipliers (per focal site, constant across neighbors)
        fd_mult = fd_cnt > 1.0 ? fd_cnt / (fd_cnt - 1.0) : 0.0
        fa_mult = fa_cnt / (fa_cnt - 1.0 + 0.001)

        sum_fd2 = 0.0; sum_fa2 = 0.0
        hf_num  = 0.0; hf_cnt  = 0
        lf_num  = 0.0

        for k in 1:size(v, 1)
            fd, fa, ft = v[k, 1], v[k, 2], v[k, 3]

            # DIND components (all neighbors)
            sum_fd2 += fd * (1.0 - fd) * fd_mult
            sum_fa2 += fa * (1.0 - fa) * fa_mult

            # high/low freq: neighbors with f_d above threshold
            # (matches dind_high_low_from_pairs in Python; both use the same mask)
            if fd > max_ancest_freq && ft ≥ min_tot_freq
                hf_num += fd * fd
                lf_num += (1.0 - fd)^2
                hf_cnt += 1
            end
        end

        den      = sum_fd2 + 0.001
        ratio    = sum_fa2 / den
        dind[i]  = isinf(ratio) ? NaN : ratio
        high_f[i] = hf_cnt > 0 ? hf_num / hf_cnt : 0.0
        low_f[i]  = hf_cnt > 0 ? lf_num / hf_cnt : 0.0
    end

    return dind, high_f, low_f
end

##############################################################################
# DataFrame output
##############################################################################

function _fs_stats_dataframe(
    info     :: Matrix{Float64},
    dind     :: Vector{Float64},
    high_freq :: Vector{Float64},
    low_freq  :: Vector{Float64},
    s_ratio  :: Vector{Float64},
    hapdaf_o :: Vector{Float64},
    hapdaf_s :: Vector{Float64},
)
    pos_col = round.(Int64, @view info[:, 1])
    daf_col = copy(info[:, 2])

    df_dind = DataFrame(
        positions = pos_col,
        daf       = daf_col,
        dind      = replace(dind,     Inf => NaN, -Inf => NaN),
        high_freq = high_freq,
        low_freq  = low_freq,
    )

    df_s = DataFrame(
        positions = pos_col,
        daf       = daf_col,
        s_ratio   = replace(s_ratio,   Inf => NaN, -Inf => NaN),
    )

    df_ho = DataFrame(
        positions = pos_col,
        daf       = daf_col,
        hapdaf_o  = replace(hapdaf_o,  Inf => NaN, -Inf => NaN),
    )

    df_hs = DataFrame(
        positions = pos_col,
        daf       = daf_col,
        hapdaf_s  = replace(hapdaf_s,  Inf => NaN, -Inf => NaN),
    )

    return df_dind, df_s, df_ho, df_hs
end

"""
    run_fs_stats(hap, ac, pos; kwargs...)
        -> (df_dind_high_low, df_s_ratio, df_hapdaf_o, df_hapdaf_s)

Compute all Flex-Sweep frequency-based statistics for a haplotype window.

Calls [`fast_sq_freq_pairs`](@ref) once to build per-focal partition-frequency
pairs, then computes DIND / high_freq / low_freq, S-ratio, hapDAF-o, and
hapDAF-s in four additional O(n_focal × n_neighbors) passes.

# Arguments

| Parameter                  | Default  | Description                                              |
|----------------------------|----------|----------------------------------------------------------|
| `hap`                      | —        | `BitMatrix` (n_hap × n_snps)                             |
| `ac`                       | —        | `Matrix{Int32}` (2 × n_snps); row 1 anc, row 2 der      |
| `pos`                      | —        | Per-site window coordinate (bp or cM)                    |
| `min_focal_freq`           | `0.25`   | Minimum focal derived-allele frequency                   |
| `max_focal_freq`           | `0.95`   | Maximum focal derived-allele frequency                   |
| `window_size`              | `50_000` | Full window width in `pos` units                         |
| `hapdaf_o_max_ancest_freq` | `0.25`   | hapDAF-o ancestral-partition frequency cap               |
| `hapdaf_o_min_tot_freq`    | `0.25`   | hapDAF-o minimum genome-wide frequency filter            |
| `hapdaf_s_max_ancest_freq` | `0.10`   | hapDAF-s ancestral-partition frequency cap (stringent)   |
| `hapdaf_s_min_tot_freq`    | `0.10`   | hapDAF-s minimum genome-wide frequency filter (stringent)|
| `dind_max_ancest_freq`     | `0.25`   | Threshold for high/low_freq classification               |
| `dind_min_tot_freq`        | `0.0`    | Minimum genome-wide frequency for high/low_freq filter   |

# Returns

Four `DataFrame`s, each with columns `positions` (Int64) and `daf` (Float64)
plus the named statistic:

1. `df_dind_high_low` — columns `dind`, `high_freq`, `low_freq`
2. `df_s_ratio`        — column  `s_ratio`
3. `df_hapdaf_o`       — column  `hapdaf_o`
4. `df_hapdaf_s`       — column  `hapdaf_s`

All floating-point results use `NaN` (not `missing`) for sites where the
statistic is undefined (empty window, division by zero, etc.).

# Example

```julia
hap, pos, cm = read_vcf("data/sample.vcf.gz")
ac  = get_allele_counts(hap)
df_dind, df_sr, df_ho, df_hs = run_fs_stats(hap, ac, pos)
```
"""
function run_fs_stats(
    hap :: BitMatrix,
    ac  :: Matrix{Int32},
    pos :: AbstractVector{<:Real};
    min_focal_freq           :: Float64 = 0.25,
    max_focal_freq           :: Float64 = 0.95,
    window_size              :: Real    = 50_000,
    hapdaf_o_max_ancest_freq :: Float64 = 0.25,
    hapdaf_o_min_tot_freq    :: Float64 = 0.25,
    hapdaf_s_max_ancest_freq :: Float64 = 0.10,
    hapdaf_s_min_tot_freq    :: Float64 = 0.10,
    dind_max_ancest_freq     :: Float64 = 0.25,
    dind_min_tot_freq        :: Float64 = 0.0,
)
    sq_freqs, info, snp_indices = fast_sq_freq_pairs(
        hap, ac, pos;
        min_focal_freq, max_focal_freq, window_size,
    )

    # Early exit: no focal SNPs in this region
    if size(info, 1) == 0
        empty = DataFrame(positions=Int64[], daf=Float64[])
        return (
            insertcols(copy(empty), :dind=>Float64[], :high_freq=>Float64[], :low_freq=>Float64[]),
            insertcols(copy(empty), :s_ratio=>Float64[]),
            insertcols(copy(empty), :hapdaf_o=>Float64[]),
            insertcols(copy(empty), :hapdaf_s=>Float64[]),
        )
    end

    dind_v, high_v, low_v = _dind_high_low_from_pairs(
        sq_freqs, info, dind_max_ancest_freq, dind_min_tot_freq,
    )
    s_ratio_v  = _s_ratio_from_pairs(sq_freqs)
    hapdaf_o_v = _hapdaf_from_pairs(sq_freqs, hapdaf_o_max_ancest_freq, hapdaf_o_min_tot_freq)
    hapdaf_s_v = _hapdaf_from_pairs(sq_freqs, hapdaf_s_max_ancest_freq, hapdaf_s_min_tot_freq)

    return _fs_stats_dataframe(info, dind_v, high_v, low_v, s_ratio_v, hapdaf_o_v, hapdaf_s_v)
end
