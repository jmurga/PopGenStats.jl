using LinearAlgebra: BLAS
using DataFrames

# EHH-based selection scan statistics
#
# Four algorithm backends, selected via multiple dispatch:
#
#   ihs(haps, pos, cm)               → PartitionAlg() (default)
#   ihs(haps, pos, cm, BitmaskAlg()) → bitmask word-ops backend
#   ihs(haps, pos, cm, SparseAlg())  → sparse bitmask (active-word enumeration)
#   ihs(haps, pos, cm, HybridAlg())  → BitmaskAlg early, PartitionAlg late
#
# PartitionAlg — counting-sort rank array ("stable-partition rank")
#   Maintains haplotypes in each allele group as a permutation vector `order`
#   plus a `cuts` array of half-open run boundaries.  One O(n) stable-partition
#   pass per extension step; no pairwise comparisons.
#
# BitmaskAlg — UInt64 word-bitwise partition
#   Groups are stored as n_words-wide bitmasks.  Splitting is 3 word-ops per word;
#   group size is popcount.  Scales as O(n_words × W) rather than O(n × W).
#   Limited by L2 overflow once n_groups > ~300 for 1000GP-scale data.
#
# SparseAlg — active-word sparse bitmask
#   Same representation as BitmaskAlg but a second-level `active` bitmask tracks
#   which words of each group are non-zero.  The split loop iterates only those
#   words, using trailing_zeros enumeration.  EHH is maintained incrementally via
#   sum_sq to avoid O(n_groups) scan each step.
#
# HybridAlg — BitmaskAlg early, PartitionAlg late
#   Runs BitmaskAlg until n_groups exceeds a cache-size threshold, then converts
#   the group state to a PartitionAlg rank array and continues with PartitionAlg.
#
# Threading: one scratch struct per thread; @threads :static gives stable threadid().


# Large sample size SparseAlg


# ##############################################################################
# iHS algorithms to test sample size
# ##############################################################################

"""Counting-sort rank-array backend for `ihs` (default)."""
struct PartitionAlg end

"""UInt64 word-bitwise backend for `ihs`. Efficient for large n_hap (≥ ~500)."""
struct BitmaskAlg end

"""Sparse bitmask backend; iterates only non-zero words per group."""
struct SparseAlg end

"""Hybrid backend: BitmaskAlg early phase, PartitionAlg late phase."""
struct HybridAlg end

# ##############################################################################
# PartitionAlg — per-thread scratch buffers and internals helpers
# ##############################################################################

struct _Scratch
    order  :: Vector{Int}
    cuts_a :: Vector{Int}
    cuts_b :: Vector{Int}
    buf0   :: Vector{Int}
    buf1   :: Vector{Int}
    idx0   :: Vector{Int}
    idx1   :: Vector{Int}
end

_Scratch(n_hap::Int) = _Scratch(
    Vector{Int}(undef, n_hap),
    Vector{Int}(undef, n_hap + 1),
    Vector{Int}(undef, n_hap + 1),
    Vector{Int}(undef, n_hap),
    Vector{Int}(undef, n_hap),
    Vector{Int}(undef, n_hap),
    Vector{Int}(undef, n_hap),
)

"""
Stable-partition `order[lo:hi]` (inclusive) by `haps[order[i], j]`.
0-allele indices come first.  Returns the count of 0-allele elements.
Uses preallocated `buf0` and `buf1` (each at least `hi-lo+1` long).
"""
@inline function _partition_run!(
    order::Vector{Int}, buf0::Vector{Int}, buf1::Vector{Int},
    lo::Int, hi::Int, haps::BitMatrix, j::Int
)::Int
    n0 = 0; n1 = 0
    @inbounds for i in lo:hi
        idx = order[i]
        if haps[idx, j]
            n1 += 1; buf1[n1] = idx
        else
            n0 += 1; buf0[n0] = idx
        end
    end
    @inbounds for i in 1:n0
        order[lo + i - 1] = buf0[i]
    end
    @inbounds for i in 1:n1
        order[lo + n0 + i - 1] = buf1[i]
    end
    return n0
end

"""
EHH from the current run-partition state.
`cuts[1:n_cuts]` are the half-open boundaries; `n` is the total group size.
"""
@inline function _ehh(cuts::Vector{Int}, n_cuts::Int, n::Int)::Float64
    n <= 1 && return NaN
    s = 0
    @inbounds for i in 1:n_cuts-1
        len = cuts[i+1] - cuts[i]
        s += len * (len - 1)
    end
    return s / (n * (n - 1))
end

"""
Compute iHH for one allele group (PartitionAlg), scanning in `direction`
(+1 = right, -1 = left) from `focal`.
"""
function _compute_ihh!(
    s::_Scratch,
    haps::BitMatrix,
    group::AbstractVector{Int},
    focal::Int,
    direction::Int,
    gaps::Vector{Float64},
    min_ehh::Float64,
    include_edges::Bool
)::Float64
    n = length(group)
    n <= 1 && return NaN
    n_sites = size(haps, 2)

    order = s.order
    buf0  = s.buf0
    buf1  = s.buf1

    @inbounds for i in 1:n
        order[i] = group[i]
    end
    s.cuts_a[1] = 1
    s.cuts_a[2] = n + 1
    n_cuts   = 2
    cur_cuts = s.cuts_a
    nxt_cuts = s.cuts_b

    ihh      = 0.0
    ehh_prev = 1.0
    reached_boundary = false

    j = focal
    while true
        j += direction
        if j < 1 || j > n_sites
            reached_boundary = true
            break
        end

        gap_idx = direction == 1 ? j - 1 : j
        @inbounds gap = gaps[gap_idx]
        gap < 0.0 && break

        n_new_cuts = 1
        @inbounds nxt_cuts[1] = cur_cuts[1]

        @inbounds for i in 1:n_cuts-1
            a       = cur_cuts[i]
            b       = cur_cuts[i+1]
            run_len = b - a

            if run_len == 1
                n_new_cuts += 1
                nxt_cuts[n_new_cuts] = b
            else
                nz = _partition_run!(order, buf0, buf1, a, b-1, haps, j)
                if 0 < nz < run_len
                    n_new_cuts += 1
                    nxt_cuts[n_new_cuts] = a + nz
                end
                n_new_cuts += 1
                nxt_cuts[n_new_cuts] = b
            end
        end

        cur_cuts, nxt_cuts = nxt_cuts, cur_cuts
        n_cuts = n_new_cuts

        ehh = _ehh(cur_cuts, n_cuts, n)

        ihh      += gap * (ehh_prev + ehh) / 2
        ehh_prev  = ehh

        ehh < min_ehh   && break
        n_cuts - 1 == n && break
    end

    if reached_boundary && ehh_prev >= min_ehh && !include_edges
        return NaN
    end
    return ihh
end

# ##############################################################################
# BitmaskAlg — per-thread scratch buffers and internals helpers
# ##############################################################################

struct _ScratchBM
    groups   :: Matrix{UInt64}   # (n_words, n_hap+1): column gi = bitmask of group gi
    gsizes   :: Vector{Int}      # gsizes[gi] = popcount(groups[:, gi])
    col_buf  :: Vector{UInt64}   # scratch column used inside _compute_ihh_bm! (overwritten)
    col_k    :: Vector{UInt64}   # stable copy of the focal column k; never overwritten
    init_buf :: Vector{UInt64}   # initial group mask written before each _compute_ihh_bm! call
end

_ScratchBM(n_hap::Int) = let nw = cld(n_hap, 64)
    _ScratchBM(
        Matrix{UInt64}(undef, nw, n_hap + 1),
        Vector{Int}(undef, n_hap + 1),
        Vector{UInt64}(undef, nw),
        Vector{UInt64}(undef, nw),
        Vector{UInt64}(undef, nw),
    )
end

"""
Extract column j of `haps` (a BitMatrix stored column-major in `haps.chunks`)
into `buf` as a packed UInt64 vector.  Handles non-word-aligned columns via
a shift-and-OR across adjacent chunks.
"""
@inline function _extract_col_bm!(
    buf::Vector{UInt64}, haps::BitMatrix, j::Int, n_hap::Int, n_words::Int
)
    chunks = haps.chunks
    bit0   = (j - 1) * n_hap       # 0-based start bit of column j
    w0     = bit0 >> 6              # index of first source chunk (0-based → 1-based: w0+1)
    shift  = bit0 & 63
    if shift == 0
        @inbounds for w in 1:n_words
            buf[w] = chunks[w0 + w]
        end
    else
        rshift = 64 - shift
        @inbounds for w in 1:n_words
            lo     = chunks[w0 + w] >> shift
            hi_idx = w0 + w + 1
            hi     = hi_idx <= length(chunks) ? chunks[hi_idx] << rshift : UInt64(0)
            buf[w] = lo | hi
        end
    end
    rem = n_hap & 63
    if rem != 0
        @inbounds buf[n_words] &= (UInt64(1) << rem) - UInt64(1)
    end
end

"""
Compute iHH for one allele group (BitmaskAlg), scanning in `direction`
(+1 = right, -1 = left) from `focal`.

`init_mask` is a view into `s.groups[:, gi]` already initialised by the caller.
`n_init` is its popcount.
"""
function _compute_ihh_bm!(
    s             :: _ScratchBM,
    haps          :: BitMatrix,
    init_mask     :: AbstractVector{UInt64},
    n_init        :: Int,
    focal         :: Int,
    direction     :: Int,
    gaps          :: Vector{Float64},
    n_hap         :: Int,
    n_words       :: Int,
    min_ehh       :: Float64,
    include_edges :: Bool,
)::Float64
    n_init <= 1 && return NaN
    n_sites = size(haps, 2)

    @inbounds for w in 1:n_words
        s.groups[w, 1] = init_mask[w]
    end
    s.gsizes[1] = n_init
    n_groups = 1
    n        = n_init

    ehh_prev = 1.0
    ihh      = 0.0
    reached_boundary = false

    j = focal
    while true
        j += direction
        if j < 1 || j > n_sites
            reached_boundary = true
            break
        end

        gap_idx = direction == 1 ? j - 1 : j
        @inbounds gap = gaps[gap_idx]
        gap < 0.0 && break

        _extract_col_bm!(s.col_buf, haps, j, n_hap, n_words)

        # Split each group by col_buf; append new g1 groups beyond old_n.
        # Two-pass per group: count first, then write — avoids corrupting gi
        # when sz0==0, and avoids clobbering an existing group with g1.
        old_n = n_groups
        @inbounds for gi in 1:old_n
            sz = s.gsizes[gi]
            sz <= 1 && continue

            sz0 = 0
            for w in 1:n_words
                sz0 += count_ones(s.groups[w, gi] & ~s.col_buf[w])
            end
            sz1 = sz - sz0
            (sz0 == 0 || sz1 == 0) && continue   # no real split at this site

            for w in 1:n_words
                g0w = s.groups[w, gi] & ~s.col_buf[w]
                s.groups[w, n_groups + 1] = s.groups[w, gi] & s.col_buf[w]
                s.groups[w, gi]           = g0w
            end
            s.gsizes[gi]           = sz0
            s.gsizes[n_groups + 1] = sz1
            n_groups += 1
        end

        sum_sq = 0
        @inbounds for gi in 1:n_groups
            k = s.gsizes[gi]; sum_sq += k * k
        end
        ehh = Float64(sum_sq - n) / Float64(n * (n - 1))

        ihh      += gap * (ehh_prev + ehh) / 2
        ehh_prev  = ehh

        ehh < min_ehh  && break
        n_groups == n  && break   # all singletons
    end

    (reached_boundary && ehh_prev >= min_ehh && !include_edges) ? NaN : ihh
end

# ##############################################################################
# PartitionAlg
# ##############################################################################
"""
    ihs(haps, pos, cm [, alg]; min_maf, min_ehh, max_gap_bp, include_edges) -> scores

Compute unstandardised iHS scores for all sites in `haps`.

`alg` selects the backend:
- `PartitionAlg()` (default) — counting-sort rank array; efficient for all sizes.
- `BitmaskAlg()` — UInt64 word-bitwise partition; ~200× faster for n_hap ≥ 500.

Uses `Threads.nthreads()` threads.  Run Julia with `-t auto` or set
`JULIA_NUM_THREADS` to control parallelism.

# Arguments
- `haps::BitMatrix`        — `(n_haps, n_sites)`, `true` = derived allele
- `pos::AbstractVector{<:Real}` — physical positions (bp)
- `cm::Vector{Float64}`    — genetic positions (cM)

# Keyword arguments
- `min_maf=0.05`           — skip sites with MAF below this threshold
- `min_ehh=0.05`           — stop EHH integration when EHH falls below this
- `max_gap_bp=200_000.0`   — physical gaps larger than this (bp) break the integral
- `include_edges=false`    — if `false`, return `NaN` when EHH does not drop
                             below `min_ehh` before reaching a chromosome end

# Returns
`Vector{Float64}` of length `n_sites`; `NaN` for sites that are skipped or
whose integral is undefined.  Positive scores indicate the derived allele
carries a longer haplotype.  Standardise by derived-allele count bins before
interpreting.
"""
function ihs(
    haps::BitMatrix,
    pos::AbstractVector{<:Real},
    cm::Vector{Float64},
    ::PartitionAlg = PartitionAlg();
    min_maf::Float64    = 0.05,
    min_ehh::Float64    = 0.05,
    max_gap_bp::Float64 = 200_000.0,
    include_edges::Bool = false,
)::Vector{Float64}
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))
    length(cm)  == n_sites || throw(ArgumentError("cm length must equal n_sites"))

    gaps = diff(cm)
    @inbounds for i in eachindex(gaps)
        pos[i+1] - pos[i] > max_gap_bp && (gaps[i] = -1.0)
    end

    scratch = [_Scratch(n_hap) for _ in 1:Threads.maxthreadid()]
    scores  = fill(NaN, n_sites)

    Threads.@threads :static for k in 1:n_sites
        s = @inbounds scratch[Threads.threadid()]

        n0 = 0; n1 = 0
        @inbounds for i in 1:n_hap
            if haps[i, k]
                n1 += 1; s.idx1[n1] = i
            else
                n0 += 1; s.idx0[n0] = i
            end
        end

        maf = min(n0, n1) / n_hap
        maf < min_maf && continue

        g0 = view(s.idx0, 1:n0)
        g1 = view(s.idx1, 1:n1)

        ihh0_fwd = _compute_ihh!(s, haps, g0, k, +1, gaps, min_ehh, include_edges)
        isnan(ihh0_fwd) && continue
        ihh0_rev = _compute_ihh!(s, haps, g0, k, -1, gaps, min_ehh, include_edges)
        isnan(ihh0_rev) && continue
        ihh0 = ihh0_fwd + ihh0_rev
        ihh0 <= 0.0 && continue

        ihh1_fwd = _compute_ihh!(s, haps, g1, k, +1, gaps, min_ehh, include_edges)
        isnan(ihh1_fwd) && continue
        ihh1_rev = _compute_ihh!(s, haps, g1, k, -1, gaps, min_ehh, include_edges)
        isnan(ihh1_rev) && continue
        ihh1 = ihh1_fwd + ihh1_rev
        ihh1 <= 0.0 && continue

        @inbounds scores[k] = log(ihh1 / ihh0)
    end

    return scores
end

# ##############################################################################
# Public API — ihs (BitmaskAlg)
# ##############################################################################

function ihs(
    haps::BitMatrix,
    pos::AbstractVector{<:Real},
    cm::Vector{Float64},
    ::BitmaskAlg;
    min_maf::Float64    = 0.05,
    min_ehh::Float64    = 0.05,
    max_gap_bp::Float64 = 200_000.0,
    include_edges::Bool = false,
)::Vector{Float64}
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))
    length(cm)  == n_sites || throw(ArgumentError("cm length must equal n_sites"))

    n_words = cld(n_hap, 64)

    gaps = diff(cm)
    @inbounds for i in eachindex(gaps)
        pos[i+1] - pos[i] > max_gap_bp && (gaps[i] = -1.0)
    end

    scratch = [_ScratchBM(n_hap) for _ in 1:Threads.maxthreadid()]
    scores  = fill(NaN, n_sites)

    Threads.@threads :static for k in 1:n_sites
        s = @inbounds scratch[Threads.threadid()]

        # Extract column k into col_k (stable throughout all 4 iHH calls).
        # col_buf is overwritten by _compute_ihh_bm! extension steps, so we
        # must not use it for anything that needs to survive across calls.
        _extract_col_bm!(s.col_k, haps, k, n_hap, n_words)
        n1 = 0
        @inbounds for w in 1:n_words
            n1 += count_ones(s.col_k[w])
        end
        n0 = n_hap - n1

        maf = min(n0, n1) / n_hap
        maf < min_maf && continue

        # Mask for the last word: zero out bits beyond n_hap
        last_mask = n_hap & 63 == 0 ? ~UInt64(0) : (UInt64(1) << (n_hap & 63)) - UInt64(1)

        # Before each _compute_ihh_bm! call, copy the appropriate mask into
        # init_buf.  _compute_ihh_bm! reads init_buf once at the start and
        # never writes it, so init_buf stays stable for both fwd and rev calls
        # of the same allele group.

        # --- g0 (ancestral allele): mask = ~col_k ---
        @inbounds for w in 1:n_words - 1
            s.init_buf[w] = ~s.col_k[w]
        end
        @inbounds s.init_buf[n_words] = ~s.col_k[n_words] & last_mask

        ihh0_fwd = _compute_ihh_bm!(s, haps, s.init_buf, n0, k, +1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(ihh0_fwd) && continue
        ihh0_rev = _compute_ihh_bm!(s, haps, s.init_buf, n0, k, -1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(ihh0_rev) && continue
        ihh0 = ihh0_fwd + ihh0_rev
        ihh0 <= 0.0 && continue

        # --- g1 (derived allele): mask = col_k ---
        @inbounds for w in 1:n_words
            s.init_buf[w] = s.col_k[w]
        end

        ihh1_fwd = _compute_ihh_bm!(s, haps, s.init_buf, n1, k, +1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(ihh1_fwd) && continue
        ihh1_rev = _compute_ihh_bm!(s, haps, s.init_buf, n1, k, -1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(ihh1_rev) && continue
        ihh1 = ihh1_fwd + ihh1_rev
        ihh1 <= 0.0 && continue

        @inbounds scores[k] = log(ihh1 / ihh0)
    end

    return scores
end

# ##############################################################################
# SparseAlg — per-thread scratch buffers and internal helpers
# ##############################################################################

struct _ScratchSparse
    groups     :: Matrix{UInt64}   # (n_words,      n_hap+1): group bitmasks
    gsizes     :: Vector{Int}      # popcount per group
    col_buf    :: Vector{UInt64}   # current extension column (overwritten each step)
    col_k      :: Vector{UInt64}   # stable focal column
    init_buf   :: Vector{UInt64}   # pre-built allele mask for each directional call
    active     :: Matrix{UInt64}   # (n_words_mask, n_hap+1): non-zero word flags
    col_active :: Vector{UInt64}   # non-zero word flags of col_buf (length n_words_mask)
end

_ScratchSparse(n_hap::Int) = let nw = cld(n_hap, 64), nm = cld(nw, 64)
    _ScratchSparse(
        Matrix{UInt64}(undef, nw, n_hap + 1),
        Vector{Int}(undef, n_hap + 1),
        Vector{UInt64}(undef, nw),
        Vector{UInt64}(undef, nw),
        Vector{UInt64}(undef, nw),
        Matrix{UInt64}(undef, nm, n_hap + 1),
        Vector{UInt64}(undef, nm),
    )
end

"""
Compute iHH for one allele group (SparseAlg), scanning in `direction` from `focal`.
Uses active-word enumeration and incremental sum_sq to minimise per-step work.
"""
function _compute_ihh_sparse!(
    s             :: _ScratchSparse,
    haps          :: BitMatrix,
    init_mask     :: AbstractVector{UInt64},
    n_init        :: Int,
    focal         :: Int,
    direction     :: Int,
    gaps          :: Vector{Float64},
    n_hap         :: Int,
    n_words       :: Int,
    n_words_mask  :: Int,
    min_ehh       :: Float64,
    include_edges :: Bool,
)::Float64
    n_init <= 1 && return NaN
    n_sites = size(haps, 2)

    # Initialise group 1 from init_mask and build active[:, 1]
    @inbounds for w in 1:n_words
        s.groups[w, 1] = init_mask[w]
    end
    s.gsizes[1] = n_init
    @inbounds for am in 1:n_words_mask
        s.active[am, 1] = UInt64(0)
    end
    @inbounds for w in 1:n_words
        if init_mask[w] != 0
            am  = (w - 1) >> 6 + 1
            bit = (w - 1) & 63
            s.active[am, 1] |= UInt64(1) << bit
        end
    end

    n_groups = 1
    n        = n_init
    sum_sq   = n_init * n_init

    ehh_prev = 1.0
    ihh      = 0.0
    reached_boundary = false

    j = focal
    while true
        j += direction
        if j < 1 || j > n_sites
            reached_boundary = true
            break
        end

        gap_idx = direction == 1 ? j - 1 : j
        @inbounds gap = gaps[gap_idx]
        gap < 0.0 && break

        _extract_col_bm!(s.col_buf, haps, j, n_hap, n_words)

        # Recompute col_active: which words of col_buf are non-zero
        @inbounds for am in 1:n_words_mask
            s.col_active[am] = UInt64(0)
        end
        @inbounds for w in 1:n_words
            if s.col_buf[w] != 0
                am  = (w - 1) >> 6 + 1
                bit = (w - 1) & 63
                s.col_active[am] |= UInt64(1) << bit
            end
        end

        old_n = n_groups
        @inbounds for gi in 1:old_n
            sz = s.gsizes[gi]
            sz <= 1 && continue

            # Pass 1: count sz1 (haps carrying derived allele at site j)
            # Only words active in both group gi and col_buf can contribute.
            sz1 = 0
            for am in 1:n_words_mask
                amask = s.active[am, gi] & s.col_active[am]
                tmp   = amask
                while tmp != 0
                    bit  = trailing_zeros(tmp)
                    w    = (am - 1) * 64 + bit + 1
                    sz1 += count_ones(s.groups[w, gi] & s.col_buf[w])
                    tmp  &= tmp - 1
                end
            end
            sz0 = sz - sz1
            (sz0 == 0 || sz1 == 0) && continue   # no real split at this site

            # Pass 2: write new group, update active bitmasks
            new_g = n_groups + 1
            for am in 1:n_words_mask
                s.active[am, new_g] = UInt64(0)
            end
            for am in 1:n_words_mask
                amask_col = s.active[am, gi] & s.col_active[am]
                tmp = amask_col
                while tmp != 0
                    bit = trailing_zeros(tmp)
                    w   = (am - 1) * 64 + bit + 1
                    g1w                = s.groups[w, gi] & s.col_buf[w]
                    s.groups[w, new_g] = g1w
                    s.groups[w, gi]   &= ~s.col_buf[w]
                    g1w != 0             && (s.active[am, new_g] |= UInt64(1) << bit)
                    s.groups[w, gi] == 0 && (s.active[am, gi]   &= ~(UInt64(1) << bit))
                    tmp &= tmp - 1
                end
            end

            s.gsizes[gi]    = sz0
            s.gsizes[new_g] = sz1
            sum_sq -= 2 * sz0 * sz1   # = (sz0^2 + sz1^2) - sz^2
            n_groups += 1
        end

        ehh = Float64(sum_sq - n) / Float64(n * (n - 1))

        ihh      += gap * (ehh_prev + ehh) / 2
        ehh_prev  = ehh

        ehh < min_ehh  && break
        n_groups == n  && break   # all singletons
    end

    (reached_boundary && ehh_prev >= min_ehh && !include_edges) ? NaN : ihh
end

function ihs(
    haps::BitMatrix,
    pos::AbstractVector{<:Real},
    cm::Vector{Float64},
    ::SparseAlg;
    min_maf::Float64    = 0.05,
    min_ehh::Float64    = 0.05,
    max_gap_bp::Float64 = 200_000.0,
    include_edges::Bool = false,
)::Vector{Float64}
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))
    length(cm)  == n_sites || throw(ArgumentError("cm length must equal n_sites"))

    n_words      = cld(n_hap, 64)
    n_words_mask = cld(n_words, 64)

    gaps = diff(cm)
    @inbounds for i in eachindex(gaps)
        pos[i+1] - pos[i] > max_gap_bp && (gaps[i] = -1.0)
    end

    scratch = [_ScratchSparse(n_hap) for _ in 1:Threads.maxthreadid()]
    scores  = fill(NaN, n_sites)

    Threads.@threads :static for k in 1:n_sites
        s = @inbounds scratch[Threads.threadid()]

        _extract_col_bm!(s.col_k, haps, k, n_hap, n_words)
        n1 = 0
        @inbounds for w in 1:n_words
            n1 += count_ones(s.col_k[w])
        end
        n0 = n_hap - n1

        maf = min(n0, n1) / n_hap
        maf < min_maf && continue

        last_mask = n_hap & 63 == 0 ? ~UInt64(0) : (UInt64(1) << (n_hap & 63)) - UInt64(1)

        @inbounds for w in 1:n_words - 1
            s.init_buf[w] = ~s.col_k[w]
        end
        @inbounds s.init_buf[n_words] = ~s.col_k[n_words] & last_mask

        ihh0_fwd = _compute_ihh_sparse!(s, haps, s.init_buf, n0, k, +1, gaps, n_hap, n_words, n_words_mask, min_ehh, include_edges)
        isnan(ihh0_fwd) && continue
        ihh0_rev = _compute_ihh_sparse!(s, haps, s.init_buf, n0, k, -1, gaps, n_hap, n_words, n_words_mask, min_ehh, include_edges)
        isnan(ihh0_rev) && continue
        ihh0 = ihh0_fwd + ihh0_rev
        ihh0 <= 0.0 && continue

        @inbounds for w in 1:n_words
            s.init_buf[w] = s.col_k[w]
        end

        ihh1_fwd = _compute_ihh_sparse!(s, haps, s.init_buf, n1, k, +1, gaps, n_hap, n_words, n_words_mask, min_ehh, include_edges)
        isnan(ihh1_fwd) && continue
        ihh1_rev = _compute_ihh_sparse!(s, haps, s.init_buf, n1, k, -1, gaps, n_hap, n_words, n_words_mask, min_ehh, include_edges)
        isnan(ihh1_rev) && continue
        ihh1 = ihh1_fwd + ihh1_rev
        ihh1 <= 0.0 && continue

        @inbounds scores[k] = log(ihh1 / ihh0)
    end

    return scores
end

# ##############################################################################
# HybridAlg — per-thread scratch buffers  and internal helpers
# ##############################################################################

struct _ScratchHybrid
    bm :: _ScratchBM
    pa :: _Scratch
end
_ScratchHybrid(n_hap::Int) = _ScratchHybrid(_ScratchBM(n_hap), _Scratch(n_hap))

"""
Convert BitmaskAlg group state to PartitionAlg rank array.
Fills `pa.order` with haplotype indices grouped by identity, and `pa.cuts_a`
with the run boundaries.  Returns `n_groups + 1` (the number of cuts).
"""
function _bm_to_partition!(pa::_Scratch, bm::_ScratchBM, n_groups::Int)::Int
    n_words = size(bm.groups, 1)
    pos = 1
    @inbounds pa.cuts_a[1] = 1
    @inbounds for gi in 1:n_groups
        for w in 1:n_words
            mask = bm.groups[w, gi]
            while mask != 0
                bit = trailing_zeros(mask)
                pa.order[pos] = (w - 1) * 64 + bit + 1   # 1-based haplotype index
                pos  += 1
                mask &= mask - 1
            end
        end
        pa.cuts_a[gi + 1] = pos
    end
    return n_groups + 1
end

"""
Compute iHH for one allele group (HybridAlg): BitmaskAlg early, PartitionAlg late.
Switches when `n_groups > switch_at` to avoid L2 cache overflow.
"""
function _compute_ihh_hybrid!(
    s             :: _ScratchHybrid,
    haps          :: BitMatrix,
    init_mask     :: AbstractVector{UInt64},
    n_init        :: Int,
    focal         :: Int,
    direction     :: Int,
    gaps          :: Vector{Float64},
    n_hap         :: Int,
    n_words       :: Int,
    switch_at     :: Int,
    min_ehh       :: Float64,
    include_edges :: Bool,
)::Float64
    n_init <= 1 && return NaN
    n_sites = size(haps, 2)

    bm = s.bm
    @inbounds for w in 1:n_words
        bm.groups[w, 1] = init_mask[w]
    end
    bm.gsizes[1] = n_init
    n_groups = 1
    n        = n_init

    ehh_prev = 1.0
    ihh      = 0.0
    reached_boundary = false
    switched = false

    j = focal

    # Phase 1: BitmaskAlg loop
    while true
        # Check switch condition before advancing to next site
        if n_groups > switch_at
            switched = true
            break
        end

        j += direction
        if j < 1 || j > n_sites
            reached_boundary = true
            break
        end

        gap_idx = direction == 1 ? j - 1 : j
        @inbounds gap = gaps[gap_idx]
        gap < 0.0 && break

        _extract_col_bm!(bm.col_buf, haps, j, n_hap, n_words)

        old_n = n_groups
        @inbounds for gi in 1:old_n
            sz = bm.gsizes[gi]
            sz <= 1 && continue

            sz0 = 0
            for w in 1:n_words
                sz0 += count_ones(bm.groups[w, gi] & ~bm.col_buf[w])
            end
            sz1 = sz - sz0
            (sz0 == 0 || sz1 == 0) && continue

            for w in 1:n_words
                g0w                        = bm.groups[w, gi] & ~bm.col_buf[w]
                bm.groups[w, n_groups + 1] = bm.groups[w, gi] & bm.col_buf[w]
                bm.groups[w, gi]           = g0w
            end
            bm.gsizes[gi]           = sz0
            bm.gsizes[n_groups + 1] = sz1
            n_groups += 1
        end

        sum_sq = 0
        @inbounds for gi in 1:n_groups
            k_sz = bm.gsizes[gi]; sum_sq += k_sz * k_sz
        end
        ehh = Float64(sum_sq - n) / Float64(n * (n - 1))

        ihh      += gap * (ehh_prev + ehh) / 2
        ehh_prev  = ehh

        ehh < min_ehh  && break
        n_groups == n  && break
    end

    # Phase 2: PartitionAlg (only when the switch fired)
    if switched
        pa     = s.pa
        n_cuts = _bm_to_partition!(pa, bm, n_groups)
        cur_cuts = pa.cuts_a
        nxt_cuts = pa.cuts_b

        while true
            j += direction
            if j < 1 || j > n_sites
                reached_boundary = true
                break
            end

            gap_idx = direction == 1 ? j - 1 : j
            @inbounds gap = gaps[gap_idx]
            gap < 0.0 && break

            n_new_cuts = 1
            @inbounds nxt_cuts[1] = cur_cuts[1]

            @inbounds for i in 1:n_cuts - 1
                a       = cur_cuts[i]
                b       = cur_cuts[i + 1]
                run_len = b - a

                if run_len == 1
                    n_new_cuts += 1
                    nxt_cuts[n_new_cuts] = b
                else
                    nz = _partition_run!(pa.order, pa.buf0, pa.buf1, a, b - 1, haps, j)
                    if 0 < nz < run_len
                        n_new_cuts += 1
                        nxt_cuts[n_new_cuts] = a + nz
                    end
                    n_new_cuts += 1
                    nxt_cuts[n_new_cuts] = b
                end
            end

            cur_cuts, nxt_cuts = nxt_cuts, cur_cuts
            n_cuts = n_new_cuts

            ehh = _ehh(cur_cuts, n_cuts, n)

            ihh      += gap * (ehh_prev + ehh) / 2
            ehh_prev  = ehh

            ehh < min_ehh   && break
            n_cuts - 1 == n && break
        end
    end

    (reached_boundary && ehh_prev >= min_ehh && !include_edges) ? NaN : ihh
end

function ihs(
    haps::BitMatrix,
    pos::AbstractVector{<:Real},
    cm::Vector{Float64},
    ::HybridAlg;
    min_maf::Float64    = 0.05,
    min_ehh::Float64    = 0.05,
    max_gap_bp::Float64 = 200_000.0,
    include_edges::Bool = false,
)::Vector{Float64}
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))
    length(cm)  == n_sites || throw(ArgumentError("cm length must equal n_sites"))

    n_words   = cld(n_hap, 64)
    switch_at = max(64, 262144 ÷ (n_words * 8))

    gaps = diff(cm)
    @inbounds for i in eachindex(gaps)
        pos[i+1] - pos[i] > max_gap_bp && (gaps[i] = -1.0)
    end

    scratch = [_ScratchHybrid(n_hap) for _ in 1:Threads.maxthreadid()]
    scores  = fill(NaN, n_sites)

    Threads.@threads :static for k in 1:n_sites
        s = @inbounds scratch[Threads.threadid()]

        _extract_col_bm!(s.bm.col_k, haps, k, n_hap, n_words)
        n1 = 0
        @inbounds for w in 1:n_words
            n1 += count_ones(s.bm.col_k[w])
        end
        n0 = n_hap - n1

        maf = min(n0, n1) / n_hap
        maf < min_maf && continue

        last_mask = n_hap & 63 == 0 ? ~UInt64(0) : (UInt64(1) << (n_hap & 63)) - UInt64(1)

        @inbounds for w in 1:n_words - 1
            s.bm.init_buf[w] = ~s.bm.col_k[w]
        end
        @inbounds s.bm.init_buf[n_words] = ~s.bm.col_k[n_words] & last_mask

        ihh0_fwd = _compute_ihh_hybrid!(s, haps, s.bm.init_buf, n0, k, +1, gaps, n_hap, n_words, switch_at, min_ehh, include_edges)
        isnan(ihh0_fwd) && continue
        ihh0_rev = _compute_ihh_hybrid!(s, haps, s.bm.init_buf, n0, k, -1, gaps, n_hap, n_words, switch_at, min_ehh, include_edges)
        isnan(ihh0_rev) && continue
        ihh0 = ihh0_fwd + ihh0_rev
        ihh0 <= 0.0 && continue

        @inbounds for w in 1:n_words
            s.bm.init_buf[w] = s.bm.col_k[w]
        end

        ihh1_fwd = _compute_ihh_hybrid!(s, haps, s.bm.init_buf, n1, k, +1, gaps, n_hap, n_words, switch_at, min_ehh, include_edges)
        isnan(ihh1_fwd) && continue
        ihh1_rev = _compute_ihh_hybrid!(s, haps, s.bm.init_buf, n1, k, -1, gaps, n_hap, n_words, switch_at, min_ehh, include_edges)
        isnan(ihh1_rev) && continue
        ihh1 = ihh1_fwd + ihh1_rev
        ihh1 <= 0.0 && continue

        @inbounds scores[k] = log(ihh1 / ihh0)
    end

    return scores
end

# ##############################################################################
# nSL — number of segregating sites by length (Ferrer-Admetlla et al. 2014)
# ##############################################################################
#
# nSL is identical to iHS in traversal; the only difference is the accumulator:
#   iHS: ihh += gap × trapezoid(ehh_prev, ehh)   (genetic-distance weighted)
#   nSL:  isl += ehh                               (count of segregating sites)
# No genetic map (cm) is needed — physical positions (pos) are used only for
# large-gap detection.

# PartitionAlg backend — mirrors _compute_ihh! with isl += ehh accumulation.
function _compute_isl!(
    s             :: _Scratch,
    haps          :: BitMatrix,
    group         :: AbstractVector{Int},
    focal         :: Int,
    direction     :: Int,
    gaps          :: Vector{Float64},
    min_ehh       :: Float64,
    include_edges :: Bool,
)::Float64
    n = length(group)
    n <= 1 && return NaN
    n_sites = size(haps, 2)

    order = s.order
    buf0  = s.buf0
    buf1  = s.buf1

    @inbounds for i in 1:n
        order[i] = group[i]
    end
    s.cuts_a[1] = 1
    s.cuts_a[2] = n + 1
    n_cuts   = 2
    cur_cuts = s.cuts_a
    nxt_cuts = s.cuts_b

    isl      = 1.0   # focal site itself: all pairs in same class trivially agree
    ehh_prev = 1.0
    reached_boundary = false

    j = focal
    while true
        j += direction
        if j < 1 || j > n_sites
            reached_boundary = true
            break
        end

        gap_idx = direction == 1 ? j - 1 : j
        @inbounds gap = gaps[gap_idx]
        gap < 0.0 && break

        n_new_cuts = 1
        @inbounds nxt_cuts[1] = cur_cuts[1]

        @inbounds for i in 1:n_cuts - 1
            a       = cur_cuts[i]
            b       = cur_cuts[i + 1]
            run_len = b - a

            if run_len == 1
                n_new_cuts += 1
                nxt_cuts[n_new_cuts] = b
            else
                nz = _partition_run!(order, buf0, buf1, a, b - 1, haps, j)
                if 0 < nz < run_len
                    n_new_cuts += 1
                    nxt_cuts[n_new_cuts] = a + nz
                end
                n_new_cuts += 1
                nxt_cuts[n_new_cuts] = b
            end
        end

        cur_cuts, nxt_cuts = nxt_cuts, cur_cuts
        n_cuts = n_new_cuts

        ehh  = _ehh(cur_cuts, n_cuts, n)
        isl     += ehh
        ehh_prev = ehh

        ehh < min_ehh   && break
        n_cuts - 1 == n && break
    end

    (reached_boundary && ehh_prev >= min_ehh && !include_edges) ? NaN : isl
end

# BitmaskAlg backend — mirrors _compute_ihh_bm! with isl += ehh accumulation.
function _compute_isl_bm!(
    s             :: _ScratchBM,
    haps          :: BitMatrix,
    init_mask     :: AbstractVector{UInt64},
    n_init        :: Int,
    focal         :: Int,
    direction     :: Int,
    gaps          :: Vector{Float64},
    n_hap         :: Int,
    n_words       :: Int,
    min_ehh       :: Float64,
    include_edges :: Bool,
)::Float64
    n_init <= 1 && return NaN
    n_sites = size(haps, 2)

    @inbounds for w in 1:n_words
        s.groups[w, 1] = init_mask[w]
    end
    s.gsizes[1] = n_init
    n_groups = 1
    n        = n_init

    isl      = 1.0   # focal site itself: all pairs in same class trivially agree
    ehh_prev = 1.0
    reached_boundary = false

    j = focal
    while true
        j += direction
        if j < 1 || j > n_sites
            reached_boundary = true
            break
        end

        gap_idx = direction == 1 ? j - 1 : j
        @inbounds gap = gaps[gap_idx]
        gap < 0.0 && break

        _extract_col_bm!(s.col_buf, haps, j, n_hap, n_words)

        old_n = n_groups
        @inbounds for gi in 1:old_n
            sz = s.gsizes[gi]
            sz <= 1 && continue

            sz0 = 0
            for w in 1:n_words
                sz0 += count_ones(s.groups[w, gi] & ~s.col_buf[w])
            end
            sz1 = sz - sz0
            (sz0 == 0 || sz1 == 0) && continue

            for w in 1:n_words
                g0w                        = s.groups[w, gi] & ~s.col_buf[w]
                s.groups[w, n_groups + 1]  = s.groups[w, gi] & s.col_buf[w]
                s.groups[w, gi]            = g0w
            end
            s.gsizes[gi]           = sz0
            s.gsizes[n_groups + 1] = sz1
            n_groups += 1
        end

        sum_sq = 0
        @inbounds for gi in 1:n_groups
            k_sz = s.gsizes[gi]; sum_sq += k_sz * k_sz
        end
        ehh = Float64(sum_sq - n) / Float64(n * (n - 1))

        isl     += ehh
        ehh_prev = ehh

        ehh < min_ehh  && break
        n_groups == n  && break
    end

    (reached_boundary && ehh_prev >= min_ehh && !include_edges) ? NaN : isl
end

# HybridAlg backend — mirrors _compute_ihh_hybrid! with isl += ehh accumulation.
function _compute_isl_hybrid!(
    s             :: _ScratchHybrid,
    haps          :: BitMatrix,
    init_mask     :: AbstractVector{UInt64},
    n_init        :: Int,
    focal         :: Int,
    direction     :: Int,
    gaps          :: Vector{Float64},
    n_hap         :: Int,
    n_words       :: Int,
    switch_at     :: Int,
    min_ehh       :: Float64,
    include_edges :: Bool,
)::Float64
    n_init <= 1 && return NaN
    n_sites = size(haps, 2)

    bm = s.bm
    @inbounds for w in 1:n_words
        bm.groups[w, 1] = init_mask[w]
    end
    bm.gsizes[1] = n_init
    n_groups = 1
    n        = n_init

    isl      = 1.0   # focal site itself: all pairs in same class trivially agree
    ehh_prev = 1.0
    reached_boundary = false
    switched = false

    j = focal

    while true
        if n_groups > switch_at
            switched = true
            break
        end

        j += direction
        if j < 1 || j > n_sites
            reached_boundary = true
            break
        end

        gap_idx = direction == 1 ? j - 1 : j
        @inbounds gap = gaps[gap_idx]
        gap < 0.0 && break

        _extract_col_bm!(bm.col_buf, haps, j, n_hap, n_words)

        old_n = n_groups
        @inbounds for gi in 1:old_n
            sz = bm.gsizes[gi]
            sz <= 1 && continue

            sz0 = 0
            for w in 1:n_words
                sz0 += count_ones(bm.groups[w, gi] & ~bm.col_buf[w])
            end
            sz1 = sz - sz0
            (sz0 == 0 || sz1 == 0) && continue

            for w in 1:n_words
                g0w                        = bm.groups[w, gi] & ~bm.col_buf[w]
                bm.groups[w, n_groups + 1] = bm.groups[w, gi] & bm.col_buf[w]
                bm.groups[w, gi]           = g0w
            end
            bm.gsizes[gi]           = sz0
            bm.gsizes[n_groups + 1] = sz1
            n_groups += 1
        end

        sum_sq = 0
        @inbounds for gi in 1:n_groups
            k_sz = bm.gsizes[gi]; sum_sq += k_sz * k_sz
        end
        ehh = Float64(sum_sq - n) / Float64(n * (n - 1))

        isl     += ehh
        ehh_prev = ehh

        ehh < min_ehh  && break
        n_groups == n  && break
    end

    if switched
        pa     = s.pa
        n_cuts = _bm_to_partition!(pa, bm, n_groups)
        cur_cuts = pa.cuts_a
        nxt_cuts = pa.cuts_b

        while true
            j += direction
            if j < 1 || j > n_sites
                reached_boundary = true
                break
            end

            gap_idx = direction == 1 ? j - 1 : j
            @inbounds gap = gaps[gap_idx]
            gap < 0.0 && break

            n_new_cuts = 1
            @inbounds nxt_cuts[1] = cur_cuts[1]

            @inbounds for i in 1:n_cuts - 1
                a       = cur_cuts[i]
                b       = cur_cuts[i + 1]
                run_len = b - a

                if run_len == 1
                    n_new_cuts += 1
                    nxt_cuts[n_new_cuts] = b
                else
                    nz = _partition_run!(pa.order, pa.buf0, pa.buf1, a, b - 1, haps, j)
                    if 0 < nz < run_len
                        n_new_cuts += 1
                        nxt_cuts[n_new_cuts] = a + nz
                    end
                    n_new_cuts += 1
                    nxt_cuts[n_new_cuts] = b
                end
            end

            cur_cuts, nxt_cuts = nxt_cuts, cur_cuts
            n_cuts = n_new_cuts

            ehh  = _ehh(cur_cuts, n_cuts, n)
            isl     += ehh
            ehh_prev = ehh

            ehh < min_ehh   && break
            n_cuts - 1 == n && break
        end
    end

    (reached_boundary && ehh_prev >= min_ehh && !include_edges) ? NaN : isl
end


"""
    nsl(haps, pos [, alg]; min_maf, min_ehh, max_gap_bp, include_edges) -> scores

Compute unstandardised nSL scores for all sites in `haps`.

nSL (Ferrer-Admetlla et al. 2014) measures the length of shared haplotype
segments around each focal site in units of *segregating sites* rather than
genetic distance, eliminating the need for a recombination map.

For each site k and allele class c, ISL_c = Σ_s EHH_c(s) summed over all
extension steps in both directions, which equals the mean number of
segregating sites in the pairwise IBS segment for pairs within class c.
nSL = log(ISL₀ / ISL₁).

`alg` selects the backend:
- `PartitionAlg()` (default) — counting-sort rank array.
- `BitmaskAlg()` — UInt64 word-bitwise partition; faster for large n_hap.
- `HybridAlg()` — BitmaskAlg until groups grow, then PartitionAlg.

# Arguments
- `haps::BitMatrix`       — `(n_haps, n_sites)`, `true` = derived allele
- `pos::AbstractVector{<:Real}` — physical positions (bp); no genetic map needed

# Keyword arguments
- `min_maf=0.05`          — skip sites with MAF below this threshold
- `min_ehh=0.05`          — stop EHH integration when EHH falls below this
- `max_gap_bp=200_000.0`  — physical gaps larger than this break the integral
- `include_edges=false`   — if `false`, return `NaN` when EHH does not drop
                            below `min_ehh` before reaching a chromosome end

# Returns
`Vector{Float64}` of length `n_sites`; `NaN` for filtered or undefined sites.
Positive scores indicate the ancestral allele has a longer shared haplotype.
Standardise by derived-allele count bins before interpreting.
"""
function nsl(
    haps::BitMatrix,
    pos::AbstractVector{<:Real},
    ::PartitionAlg = PartitionAlg();
    min_maf::Float64    = 0.05,
    min_ehh::Float64    = 0.05,
    max_gap_bp::Float64 = 200_000.0,
    include_edges::Bool = false,
)::Vector{Float64}
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))

    gaps = diff(pos)
    @inbounds for i in eachindex(gaps)
        gaps[i] > max_gap_bp && (gaps[i] = -1.0)
    end

    scratch = [_Scratch(n_hap) for _ in 1:Threads.maxthreadid()]
    scores  = fill(NaN, n_sites)

    Threads.@threads :static for k in 1:n_sites
        s = @inbounds scratch[Threads.threadid()]

        n1 = 0
        @inbounds for i in 1:n_hap
            haps[i, k] && (n1 += 1)
        end
        n0 = n_hap - n1

        min(n0, n1) / n_hap < min_maf && continue

        jj0 = 0; jj1 = 0
        @inbounds for i in 1:n_hap
            if haps[i, k]
                jj1 += 1; s.idx1[jj1] = i
            else
                jj0 += 1; s.idx0[jj0] = i
            end
        end

        isl0_fwd = _compute_isl!(s, haps, view(s.idx0, 1:n0), k, +1, gaps, min_ehh, include_edges)
        isnan(isl0_fwd) && continue
        isl0_rev = _compute_isl!(s, haps, view(s.idx0, 1:n0), k, -1, gaps, min_ehh, include_edges)
        isnan(isl0_rev) && continue
        isl1_fwd = _compute_isl!(s, haps, view(s.idx1, 1:n1), k, +1, gaps, min_ehh, include_edges)
        isnan(isl1_fwd) && continue
        isl1_rev = _compute_isl!(s, haps, view(s.idx1, 1:n1), k, -1, gaps, min_ehh, include_edges)
        isnan(isl1_rev) && continue

        isl0 = isl0_fwd + isl0_rev
        isl1 = isl1_fwd + isl1_rev
        (isl0 <= 0.0 || isl1 <= 0.0) && continue

        @inbounds scores[k] = log(isl1 / isl0)
    end

    return scores
end

# ##############################################################################
# nsl (BitmaskAlg)
# ##############################################################################

function nsl(
    haps::BitMatrix,
    pos::AbstractVector{<:Real},
    ::BitmaskAlg;
    min_maf::Float64    = 0.05,
    min_ehh::Float64    = 0.05,
    max_gap_bp::Float64 = 200_000.0,
    include_edges::Bool = false,
)::Vector{Float64}
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))

    n_words = cld(n_hap, 64)

    gaps = diff(pos)
    @inbounds for i in eachindex(gaps)
        gaps[i] > max_gap_bp && (gaps[i] = -1.0)
    end

    scratch = [_ScratchBM(n_hap) for _ in 1:Threads.maxthreadid()]
    scores  = fill(NaN, n_sites)

    Threads.@threads :static for k in 1:n_sites
        s = @inbounds scratch[Threads.threadid()]

        _extract_col_bm!(s.col_k, haps, k, n_hap, n_words)
        n1 = 0
        @inbounds for w in 1:n_words
            n1 += count_ones(s.col_k[w])
        end
        n0 = n_hap - n1

        min(n0, n1) / n_hap < min_maf && continue

        last_mask = n_hap & 63 == 0 ? ~UInt64(0) : (UInt64(1) << (n_hap & 63)) - UInt64(1)

        @inbounds for w in 1:n_words - 1
            s.init_buf[w] = ~s.col_k[w]
        end
        @inbounds s.init_buf[n_words] = ~s.col_k[n_words] & last_mask

        isl0_fwd = _compute_isl_bm!(s, haps, s.init_buf, n0, k, +1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(isl0_fwd) && continue
        isl0_rev = _compute_isl_bm!(s, haps, s.init_buf, n0, k, -1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(isl0_rev) && continue
        isl0 = isl0_fwd + isl0_rev
        isl0 <= 0.0 && continue

        @inbounds for w in 1:n_words
            s.init_buf[w] = s.col_k[w]
        end

        isl1_fwd = _compute_isl_bm!(s, haps, s.init_buf, n1, k, +1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(isl1_fwd) && continue
        isl1_rev = _compute_isl_bm!(s, haps, s.init_buf, n1, k, -1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(isl1_rev) && continue
        isl1 = isl1_fwd + isl1_rev
        isl1 <= 0.0 && continue

        @inbounds scores[k] = log(isl1 / isl0)
    end

    return scores
end

# ##############################################################################
# Public API — nsl (HybridAlg)
# ##############################################################################

function nsl(
    haps::BitMatrix,
    pos::AbstractVector{<:Real},
    ::HybridAlg;
    min_maf::Float64    = 0.05,
    min_ehh::Float64    = 0.05,
    max_gap_bp::Float64 = 200_000.0,
    include_edges::Bool = false,
)::Vector{Float64}
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))

    n_words   = cld(n_hap, 64)
    switch_at = max(64, 262144 ÷ (n_words * 8))

    gaps = diff(pos)
    @inbounds for i in eachindex(gaps)
        gaps[i] > max_gap_bp && (gaps[i] = -1.0)
    end

    scratch = [_ScratchHybrid(n_hap) for _ in 1:Threads.maxthreadid()]
    scores  = fill(NaN, n_sites)

    Threads.@threads :static for k in 1:n_sites
        s = @inbounds scratch[Threads.threadid()]

        _extract_col_bm!(s.bm.col_k, haps, k, n_hap, n_words)
        n1 = 0
        @inbounds for w in 1:n_words
            n1 += count_ones(s.bm.col_k[w])
        end
        n0 = n_hap - n1

        min(n0, n1) / n_hap < min_maf && continue

        last_mask = n_hap & 63 == 0 ? ~UInt64(0) : (UInt64(1) << (n_hap & 63)) - UInt64(1)

        @inbounds for w in 1:n_words - 1
            s.bm.init_buf[w] = ~s.bm.col_k[w]
        end
        @inbounds s.bm.init_buf[n_words] = ~s.bm.col_k[n_words] & last_mask

        isl0_fwd = _compute_isl_hybrid!(s, haps, s.bm.init_buf, n0, k, +1, gaps, n_hap, n_words, switch_at, min_ehh, include_edges)
        isnan(isl0_fwd) && continue
        isl0_rev = _compute_isl_hybrid!(s, haps, s.bm.init_buf, n0, k, -1, gaps, n_hap, n_words, switch_at, min_ehh, include_edges)
        isnan(isl0_rev) && continue
        isl0 = isl0_fwd + isl0_rev
        isl0 <= 0.0 && continue

        @inbounds for w in 1:n_words
            s.bm.init_buf[w] = s.bm.col_k[w]
        end

        isl1_fwd = _compute_isl_hybrid!(s, haps, s.bm.init_buf, n1, k, +1, gaps, n_hap, n_words, switch_at, min_ehh, include_edges)
        isnan(isl1_fwd) && continue
        isl1_rev = _compute_isl_hybrid!(s, haps, s.bm.init_buf, n1, k, -1, gaps, n_hap, n_words, switch_at, min_ehh, include_edges)
        isnan(isl1_rev) && continue
        isl1 = isl1_fwd + isl1_rev
        isl1 <= 0.0 && continue

        @inbounds scores[k] = log(isl1 / isl0)
    end

    return scores
end

# ##############################################################################
# iHSL / riHS — local-cluster EHH selection scores
# ##############################################################################
#
# iHSLAlg       full bitwise pairwise Hamming recompute per MAF-passing site
# iHSLSlideAlg  sliding window incremental dist_mat update every site
#
# Reference: HaploSweep (Zhao et al. 2024; https://doi.org/10.1093/molbev/msae192)

"""Per-haplotype local-cluster iHHS backend (full recompute each site)."""
struct iHSLAlg end

"""Per-haplotype local-cluster iHHS backend (sliding window Hamming update)."""
struct iHSLSlideAlg end

const _WIN_HALF  = 200                    # ±200 SNPs around each focal site
const _WIN_LEN   = 2 * _WIN_HALF          # 400-SNP maximum window
const _WIN_WORDS = cld(_WIN_LEN + 1, 64)  # 7 UInt64 words cover up to 401 SNPs

struct _ScratchIHSL
    hap_win      :: Matrix{UInt64}  # (_WIN_WORDS, n_hap): hap-major packed window alleles
    col_buf      :: Vector{UInt64}  # (n_words): scratch for _extract_col_bm!
    dist_mat     :: Matrix{Int16}   # (n_hap, n_hap): full pairwise Hamming distances
    dist_buf     :: Vector{Int16}   # (n_hap): one row of distances (scratch)
    nn_buf       :: Vector{Int}     # (n_hap): scratch for partialsort! indices
    idx0         :: Vector{Int}     # (n_hap): ancestral haplotype indices (1-based)
    idx1         :: Vector{Int}     # (n_hap): derived haplotype indices (1-based)
    cluster_mask :: Vector{UInt64}  # (n_words): bitmask for one cluster
    bits_new     :: Vector{Int8}    # (n_hap): expanded bits of entering column (Option 5)
    bits_old     :: Vector{Int8}    # (n_hap): expanded bits of exiting column (Option 5)
    bm           :: _ScratchBM      # per-cluster EHH integration scratch
    lo_prev      :: Ref{Int}        # lo of previous window (-1 = uninitialized)
    hi_prev      :: Ref{Int}        # hi of previous window
end

function _ScratchIHSL(n_hap::Int)
    n_words = cld(n_hap, 64)
    _ScratchIHSL(
        zeros(UInt64, _WIN_WORDS, n_hap),
        Vector{UInt64}(undef, n_words),
        Matrix{Int16}(undef, n_hap, n_hap),
        Vector{Int16}(undef, n_hap),
        Vector{Int}(undef, n_hap),
        Vector{Int}(undef, n_hap),
        Vector{Int}(undef, n_hap),
        zeros(UInt64, n_words),
        Vector{Int8}(undef, n_hap),
        Vector{Int8}(undef, n_hap),
        _ScratchBM(n_hap),
        Ref(-1),
        Ref(-1),
    )
end

# Transpose site-major BitMatrix columns [lo:hi] into haplotype-major packed matrix.
# hap_win[:, i] = haplotype i's alleles at sites [lo:hi] packed into UInt64 words.
function _build_hap_window!(
    hap_win :: Matrix{UInt64},
    haps    :: BitMatrix,
    lo      :: Int,
    hi      :: Int,
    n_hap   :: Int,
    n_words :: Int,
    col_buf :: Vector{UInt64},
)
    fill!(hap_win, UInt64(0))
    @inbounds for s_rel in 0:(hi - lo)
        _extract_col_bm!(col_buf, haps, lo + s_rel, n_hap, n_words)
        win_word = (s_rel >> 6) + 1
        win_bit  = s_rel & 63
        for i in 0:(n_hap - 1)
            bit_val = (col_buf[(i >> 6) + 1] >> (i & 63)) & UInt64(1)
            hap_win[win_word, i + 1] |= bit_val << win_bit
        end
    end
end

# Full O(n²×n_words_win) pairwise Hamming distance matrix over the window.
function _pairwise_hamming!(
    dist_mat    :: Matrix{Int16},
    hap_win     :: Matrix{UInt64},
    n_hap       :: Int,
    n_words_win :: Int,
)
    @inbounds for j in 1:n_hap
        dist_mat[j, j] = Int16(0)
        for i in 1:(j - 1)
            d = 0
            for w in 1:n_words_win
                d += count_ones(hap_win[w, i] ⊻ hap_win[w, j])
            end
            d16 = Int16(d)
            dist_mat[i, j] = d16
            dist_mat[j, i] = d16
        end
    end
end

# Unpack packed UInt64 column into per-haplotype Int8 bit vector.
@inline function _expand_bits!(bits::Vector{Int8}, col::Vector{UInt64}, n_hap::Int)
    @inbounds for i in 0:(n_hap - 1)
        bits[i + 1] = Int8((col[(i >> 6) + 1] >> (i & 63)) & 1)
    end
end

# Sliding update: add entering column and subtract exiting column.
function _update_hamming_slide!(
    dist_mat :: Matrix{Int16},
    bits_new :: Vector{Int8},
    bits_old :: Vector{Int8},
    n_hap    :: Int,
)
    @inbounds for j in 1:n_hap
        bn_j = bits_new[j]; bo_j = bits_old[j]
        for i in 1:(j - 1)
            delta = Int16(bits_new[i] ⊻ bn_j) - Int16(bits_old[i] ⊻ bo_j)
            dist_mat[i, j] += delta
            dist_mat[j, i] += delta
        end
    end
end

# Sliding update: add entering column only (window expanding at left boundary).
function _update_hamming_add!(
    dist_mat :: Matrix{Int16},
    bits_new :: Vector{Int8},
    n_hap    :: Int,
)
    @inbounds for j in 1:n_hap
        bn_j = bits_new[j]
        for i in 1:(j - 1)
            delta = Int16(bits_new[i] ⊻ bn_j)
            dist_mat[i, j] += delta
            dist_mat[j, i] += delta
        end
    end
end

# Sliding update: subtract exiting column only (window contracting at right boundary).
function _update_hamming_remove!(
    dist_mat :: Matrix{Int16},
    bits_old :: Vector{Int8},
    n_hap    :: Int,
)
    @inbounds for j in 1:n_hap
        bo_j = bits_old[j]
        for i in 1:(j - 1)
            delta = -Int16(bits_old[i] ⊻ bo_j)
            dist_mat[i, j] += delta
            dist_mat[j, i] += delta
        end
    end
end

# Build cluster bitmask for haplotype j_global within allele class idx_c[1:n_c].
# The R nearest neighbours (by dist_mat) are found via partialsort!; j_global
# itself always has distance 0 and is thus always included in the cluster.
function _build_cluster_mask!(
    cluster_mask :: Vector{UInt64},
    dist_mat     :: Matrix{Int16},
    idx_c        :: Vector{Int},
    n_c          :: Int,
    j_global     :: Int,
    R            :: Int,
    dist_buf     :: Vector{Int16},
    nn_buf       :: Vector{Int},
    n_words      :: Int,
)
    @inbounds for ii in 1:n_c
        dist_buf[ii] = dist_mat[j_global, idx_c[ii]]
        nn_buf[ii]   = ii
    end
    # Inline partial selection sort — zero allocations (avoids closure + key array from partialsort!)
    @inbounds for r in 1:R
        best = r
        for ii in (r + 1):n_c
            dist_buf[nn_buf[ii]] < dist_buf[nn_buf[best]] && (best = ii)
        end
        nn_buf[r], nn_buf[best] = nn_buf[best], nn_buf[r]
    end
    fill!(cluster_mask, UInt64(0))
    @inbounds for r in 1:R
        gi = idx_c[nn_buf[r]] - 1   # 0-based haplotype index
        cluster_mask[(gi >> 6) + 1] |= UInt64(1) << (gi & 63)
    end
end

# Compute mean iHHL and mean riHS over all haplotypes in allele class idx_c[1:n_c].
# Returns (mean_iHHL, mean_riHS); NaN for either if the whole-class iHH is undefined.
function _compute_ihhl_class!(
    s             :: _ScratchIHSL,
    haps          :: BitMatrix,
    idx_c         :: Vector{Int},
    n_c           :: Int,
    focal         :: Int,
    gaps          :: Vector{Float64},
    n_hap         :: Int,
    n_words       :: Int,
    R             :: Int,
    min_ehh       :: Float64,
    include_edges :: Bool,
)::Tuple{Float64, Float64}
    n_c <= 1 && return (NaN, NaN)

    # Build whole-class bitmask into s.bm.init_buf.
    # _compute_ihh_bm! only reads init_mask at the start (never modifies it),
    # so init_buf remains stable across both the fwd and rev whole-class calls.
    fill!(s.bm.init_buf, UInt64(0))
    @inbounds for ii in 1:n_c
        gi = idx_c[ii] - 1
        s.bm.init_buf[(gi >> 6) + 1] |= UInt64(1) << (gi & 63)
    end

    ihh_c_fwd = _compute_ihh_bm!(s.bm, haps, s.bm.init_buf, n_c, focal, +1, gaps, n_hap, n_words, min_ehh, include_edges)
    isnan(ihh_c_fwd) && return (NaN, NaN)
    ihh_c_rev = _compute_ihh_bm!(s.bm, haps, s.bm.init_buf, n_c, focal, -1, gaps, n_hap, n_words, min_ehh, include_edges)
    isnan(ihh_c_rev) && return (NaN, NaN)
    ihh_c = ihh_c_fwd + ihh_c_rev
    ihh_c <= 0.0 && return (NaN, NaN)

    # Per-haplotype cluster iHHL. s.cluster_mask is independent of s.bm.init_buf.
    ihhl_sum = 0.0
    rihs_sum = 0.0
    n_valid  = 0
    @inbounds for ii in 1:n_c
        j_global = idx_c[ii]
        _build_cluster_mask!(s.cluster_mask, s.dist_mat, idx_c, n_c, j_global, R,
                              s.dist_buf, s.nn_buf, n_words)

        ihhl_fwd = _compute_ihh_bm!(s.bm, haps, s.cluster_mask, R, focal, +1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(ihhl_fwd) && continue
        ihhl_rev = _compute_ihh_bm!(s.bm, haps, s.cluster_mask, R, focal, -1, gaps, n_hap, n_words, min_ehh, include_edges)
        isnan(ihhl_rev) && continue
        ihhl_j = ihhl_fwd + ihhl_rev
        ihhl_j <= 0.0 && continue

        ihhl_sum += ihhl_j
        rihs_sum += log(ihhl_j / ihh_c)
        n_valid  += 1
    end

    n_valid == 0 && return (NaN, NaN)
    return (ihhl_sum / n_valid, rihs_sum / n_valid)
end

# ##############################################################################
# Public API — ihs_local (iHSLAlg)
# ##############################################################################

"""
    ihs_local(haps, pos, cm, iHSLAlg(); ...) -> (iHSL, riHS0, riHS1)

Compute iHSL and riHS scores using per-haplotype local cluster EHH.

For each focal site k and allele class c, pairwise Hamming distances over the
±200-SNP window are recomputed from scratch (Option 4 — bitwise XOR+popcount).

Returns a NamedTuple with:
- `iHSL`  — log(mean_iHHL₁ / mean_iHHL₀) per site
- `riHS0` — mean log(iHHL(j) / iHH₀) over ancestral class per site
- `riHS1` — mean log(iHHL(j) / iHH₁) over derived class per site

`NaN` for sites that fail the MAF filter or whose EHH integral is undefined.
"""
function ihs_local(
    haps::BitMatrix,
    pos::AbstractVector{<:Real},
    cm::Vector{Float64},
    ::iHSLAlg;
    min_maf::Float64    = 0.05,
    min_ehh::Float64    = 0.05,
    max_gap_bp::Float64 = 200_000.0,
    include_edges::Bool = false,
    r::Float64          = 0.1,
)
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))
    length(cm)  == n_sites || throw(ArgumentError("cm length must equal n_sites"))

    n_words = cld(n_hap, 64)

    gaps = diff(cm)
    @inbounds for i in eachindex(gaps)
        pos[i + 1] - pos[i] > max_gap_bp && (gaps[i] = -1.0)
    end

    scratch      = [_ScratchIHSL(n_hap) for _ in 1:Threads.maxthreadid()]
    iHSL_scores  = fill(NaN, n_sites)
    riHS0_scores = fill(NaN, n_sites)
    riHS1_scores = fill(NaN, n_sites)

    Threads.@threads :static for k in 1:n_sites
        s = @inbounds scratch[Threads.threadid()]

        _extract_col_bm!(s.col_buf, haps, k, n_hap, n_words)
        n1 = 0
        @inbounds for w in 1:n_words
            n1 += count_ones(s.col_buf[w])
        end
        n0 = n_hap - n1
        min(n0, n1) / n_hap < min_maf && continue

        jj0 = 0; jj1 = 0
        @inbounds for i in 0:(n_hap - 1)
            if (s.col_buf[(i >> 6) + 1] >> (i & 63)) & 1 == 1
                jj1 += 1; s.idx1[jj1] = i + 1
            else
                jj0 += 1; s.idx0[jj0] = i + 1
            end
        end

        lo = max(1, k - _WIN_HALF)
        hi = min(n_sites, k + _WIN_HALF)
        n_words_win = cld(hi - lo + 1, 64)

        _build_hap_window!(s.hap_win, haps, lo, hi, n_hap, n_words, s.col_buf)
        _pairwise_hamming!(s.dist_mat, s.hap_win, n_hap, n_words_win)

        R0 = min(max(round(Int, r * n0), round(Int, 0.02 * n_hap), 8), n0)
        R1 = min(max(round(Int, r * n1), round(Int, 0.02 * n_hap), 8), n1)

        (ihhl0, rihs0) = _compute_ihhl_class!(s, haps, s.idx0, n0, k, gaps,
                                               n_hap, n_words, R0, min_ehh, include_edges)
        isnan(ihhl0) && continue
        (ihhl1, rihs1) = _compute_ihhl_class!(s, haps, s.idx1, n1, k, gaps,
                                               n_hap, n_words, R1, min_ehh, include_edges)
        isnan(ihhl1) && continue
        (ihhl0 <= 0.0 || ihhl1 <= 0.0) && continue

        @inbounds iHSL_scores[k]  = log(ihhl1 / ihhl0)
        @inbounds riHS0_scores[k] = rihs0
        @inbounds riHS1_scores[k] = rihs1
    end

    return (iHSL = iHSL_scores, riHS0 = riHS0_scores, riHS1 = riHS1_scores)
end

# ##############################################################################
# Public API — ihs_local (iHSLSlideAlg)
# ##############################################################################

"""
    ihs_local(haps, pos, cm, iHSLSlideAlg(); ...) -> (iHSL, riHS0, riHS1)

Compute iHSL and riHS scores using per-haplotype local cluster EHH.

The pairwise Hamming distance matrix is updated incrementally as the
±200-SNP window slides (Option 5): one column enters and one exits per
step, giving O(n²) update cost vs O(n²·n_words) for Option 4.  Uses
`@threads :static` so each thread owns a contiguous range of sites and
maintains its own dist_mat across steps.

Results are numerically identical to `iHSLAlg` to floating-point precision.
"""
function ihs_local(
    haps::BitMatrix,
    pos::AbstractVector{<:Real},
    cm::Vector{Float64},
    ::iHSLSlideAlg;
    min_maf::Float64    = 0.05,
    min_ehh::Float64    = 0.05,
    max_gap_bp::Float64 = 200_000.0,
    include_edges::Bool = false,
    r::Float64          = 0.1,
)
    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))
    length(cm)  == n_sites || throw(ArgumentError("cm length must equal n_sites"))

    n_words = cld(n_hap, 64)

    gaps = diff(cm)
    @inbounds for i in eachindex(gaps)
        pos[i + 1] - pos[i] > max_gap_bp && (gaps[i] = -1.0)
    end

    scratch      = [_ScratchIHSL(n_hap) for _ in 1:Threads.maxthreadid()]
    iHSL_scores  = fill(NaN, n_sites)
    riHS0_scores = fill(NaN, n_sites)
    riHS1_scores = fill(NaN, n_sites)

    Threads.@threads :static for k in 1:n_sites
        s = @inbounds scratch[Threads.threadid()]

        lo   = max(1, k - _WIN_HALF)
        hi   = min(n_sites, k + _WIN_HALF)
        lo_p = s.lo_prev[]
        hi_p = s.hi_prev[]

        if lo_p == -1
            # First site for this thread: full recompute.
            n_words_win = cld(hi - lo + 1, 64)
            _build_hap_window!(s.hap_win, haps, lo, hi, n_hap, n_words, s.col_buf)
            _pairwise_hamming!(s.dist_mat, s.hap_win, n_hap, n_words_win)
        elseif lo == lo_p && hi == hi_p + 1
            # Left boundary: window expands right, no column exits.
            _extract_col_bm!(s.col_buf, haps, hi, n_hap, n_words)
            _expand_bits!(s.bits_new, s.col_buf, n_hap)
            _update_hamming_add!(s.dist_mat, s.bits_new, n_hap)
        elseif lo == lo_p + 1 && hi == hi_p + 1
            # Interior slide: column lo_p exits, column hi enters.
            _extract_col_bm!(s.col_buf, haps, hi, n_hap, n_words)
            _expand_bits!(s.bits_new, s.col_buf, n_hap)
            _extract_col_bm!(s.col_buf, haps, lo_p, n_hap, n_words)
            _expand_bits!(s.bits_old, s.col_buf, n_hap)
            _update_hamming_slide!(s.dist_mat, s.bits_new, s.bits_old, n_hap)
        elseif lo == lo_p + 1 && hi == hi_p
            # Right boundary: window contracts left, no column enters.
            _extract_col_bm!(s.col_buf, haps, lo_p, n_hap, n_words)
            _expand_bits!(s.bits_old, s.col_buf, n_hap)
            _update_hamming_remove!(s.dist_mat, s.bits_old, n_hap)
        else
            # Safety fallback (e.g. unexpected window jump).
            n_words_win = cld(hi - lo + 1, 64)
            _build_hap_window!(s.hap_win, haps, lo, hi, n_hap, n_words, s.col_buf)
            _pairwise_hamming!(s.dist_mat, s.hap_win, n_hap, n_words_win)
        end

        s.lo_prev[] = lo
        s.hi_prev[] = hi

        # MAF filter and class partition (after dist_mat is updated for this site).
        _extract_col_bm!(s.col_buf, haps, k, n_hap, n_words)
        n1 = 0
        @inbounds for w in 1:n_words
            n1 += count_ones(s.col_buf[w])
        end
        n0 = n_hap - n1
        min(n0, n1) / n_hap < min_maf && continue

        jj0 = 0; jj1 = 0
        @inbounds for i in 0:(n_hap - 1)
            if (s.col_buf[(i >> 6) + 1] >> (i & 63)) & 1 == 1
                jj1 += 1; s.idx1[jj1] = i + 1
            else
                jj0 += 1; s.idx0[jj0] = i + 1
            end
        end

        R0 = min(max(round(Int, r * n0), round(Int, 0.02 * n_hap), 8), n0)
        R1 = min(max(round(Int, r * n1), round(Int, 0.02 * n_hap), 8), n1)

        (ihhl0, rihs0) = _compute_ihhl_class!(s, haps, s.idx0, n0, k, gaps,
                                               n_hap, n_words, R0, min_ehh, include_edges)
        isnan(ihhl0) && continue
        (ihhl1, rihs1) = _compute_ihhl_class!(s, haps, s.idx1, n1, k, gaps,
                                               n_hap, n_words, R1, min_ehh, include_edges)
        isnan(ihhl1) && continue
        (ihhl0 <= 0.0 || ihhl1 <= 0.0) && continue

        @inbounds iHSL_scores[k]  = log(ihhl1 / ihhl0)
        @inbounds riHS0_scores[k] = rihs0
        @inbounds riHS1_scores[k] = rihs1
    end

    return (iHSL = iHSL_scores, riHS0 = riHS0_scores, riHS1 = riHS1_scores)
end

# ##############################################################################
# iSAFE / SAFE — HAF-based selection score (Akbari et al. 2018, https://doi.org/10.1038/nmeth.4606)
# ##############################################################################
#
# SAFE scores every SNP in a region using:
#   HAF[j] = Σ_s hap[j,s]·cnt[s]     O(n_hap·n_snps) matrix-vector product
#   H[s]   = Σ_{j∈C_s} HAF[j]        sum of carrier HAF scores
#   K[s]   = |{HAF[j] : j∈C_s}|      distinct carrier HAF values
#   SAFE[s]= combined (φ-κ)/σ score
#
# iSAFE wraps SAFE in a sliding window (W=300, step=150 SNPs), identifies
# tier-1/2 candidate SNPs, builds the Ψ matrix, and scores candidates via
# weighted projection onto window-HAF distributions.
#
# Key optimisation over Python reference:
#   HAF = hap_f * cnt   O(n_hap·W) BLAS-2
#   vs. (hap.T @ hap).sum(1)  O(n_hap²·W)  — ~1000× slower for n_hap=1000

struct _ScratchSAFE
    hap_f    :: Matrix{Float64}  # (n_hap, max_win)
    haf      :: Vector{Float64}  # (n_hap)
    cnt      :: Vector{Float64}  # (max_win): allele counts per site
    H        :: Vector{Float64}  # (max_win): Σ carrier HAF per site
    K        :: Vector{Int}      # (max_win): distinct carrier HAF count
    phi      :: Vector{Float64}  # (max_win)
    kappa    :: Vector{Float64}  # (max_win)
    safe_v   :: Vector{Float64}  # (max_win): SAFE scores
    freq_v   :: Vector{Float64}  # (max_win): DAF per site
    rank_v   :: Vector{Int}      # (max_win): min-rank descending
    sort_idx :: Vector{Int}      # (max_win): argsort scratch
    sort_buf :: Vector{Float64}  # (n_hap): carrier-HAF scratch for K
end

_ScratchSAFE(n_hap::Int, max_win::Int) = _ScratchSAFE(
    Matrix{Float64}(undef, n_hap, max_win),
    Vector{Float64}(undef, n_hap),
    Vector{Float64}(undef, max_win),
    Vector{Float64}(undef, max_win),
    Vector{Int}(undef, max_win),
    Vector{Float64}(undef, max_win),
    Vector{Float64}(undef, max_win),
    Vector{Float64}(undef, max_win),
    Vector{Float64}(undef, max_win),
    Vector{Int}(undef, max_win),
    Vector{Int}(undef, max_win),
    Vector{Float64}(undef, n_hap),
)

function _safe_rolling_windows(n_snps::Int, w_size::Int, w_step::Int)
    wins = Tuple{Int,Int}[]
    lo = 1
    while lo + w_size - 1 < n_snps      # strict <: mirrors Python's w_end < total_variant_count
        push!(wins, (lo, lo + w_size - 1))
        lo += w_step
    end
    return wins
end

@inline function _safe_fill_hap_f!(sc::_ScratchSAFE, haps::BitMatrix, lo::Int, n_win::Int, n_hap::Int)
    @inbounds for s in 1:n_win
        col = lo + s - 1
        for j in 1:n_hap
            sc.hap_f[j, s] = Float64(haps[j, col])
        end
    end
end

function _safe_haf_and_H!(sc::_ScratchSAFE, n_win::Int, n_hap::Int)
    hap_f = view(sc.hap_f, 1:n_hap, 1:n_win)
    cnt   = view(sc.cnt,   1:n_win)
    H     = view(sc.H,     1:n_win)
    @inbounds for s in 1:n_win
        c = 0.0
        for j in 1:n_hap; c += sc.hap_f[j, s]; end
        cnt[s] = c
    end
    BLAS.gemv!('N', 1.0, hap_f, cnt, 0.0, sc.haf)
    BLAS.gemv!('T', 1.0, hap_f, sc.haf, 0.0, H)
end

function _safe_n_unique_haf(haf::Vector{Float64}, sort_buf::Vector{Float64}, n_hap::Int)::Int
    @inbounds for j in 1:n_hap; sort_buf[j] = haf[j]; end
    sort!(view(sort_buf, 1:n_hap))
    k = 1
    @inbounds for j in 2:n_hap
        sort_buf[j] != sort_buf[j-1] && (k += 1)
    end
    return k
end

function _safe_compute_K!(sc::_ScratchSAFE, n_win::Int, n_hap::Int)
    @inbounds for s in 1:n_win
        n_c = 0
        for j in 1:n_hap
            if sc.hap_f[j, s] > 0.5
                n_c += 1
                sc.sort_buf[n_c] = sc.haf[j]
            end
        end
        if n_c <= 1
            sc.K[s] = n_c
        else
            sort!(view(sc.sort_buf, 1:n_c))
            k = 1
            for i in 2:n_c
                sc.sort_buf[i] != sc.sort_buf[i-1] && (k += 1)
            end
            sc.K[s] = k
        end
    end
end

function _safe_scores!(sc::_ScratchSAFE, n_win::Int, n_hap::Int, haf_total::Float64, n_unique_haf::Int)
    inv_haf  = haf_total    > 0.0 ? 1.0 / haf_total    : 0.0
    inv_uniq = n_unique_haf > 0   ? 1.0 / n_unique_haf  : 0.0
    inv_nhap = 1.0 / n_hap
    @inbounds for s in 1:n_win
        sc.phi[s]    = sc.H[s]   * inv_haf
        sc.kappa[s]  = sc.K[s]   * inv_uniq
        sc.freq_v[s] = sc.cnt[s] * inv_nhap
    end
    p1_max    = -Inf
    p1_argmax = 1
    @inbounds for s in 1:n_win
        diff = sc.phi[s] - sc.kappa[s]
        s1   = sc.kappa[s] * (1.0 - sc.kappa[s])
        s1   = s1 > 0.0 ? sqrt(s1) : 1.0
        p1   = diff / s1
        sc.safe_v[s] = p1
        if p1 > p1_max; p1_max = p1; p1_argmax = s; end
    end
    nu = sc.freq_v[p1_argmax]
    @inbounds for s in 1:n_win
        p1   = sc.safe_v[s]
        diff = sc.phi[s] - sc.kappa[s]
        f_s  = sc.freq_v[s]
        s2   = f_s * (1.0 - f_s)
        s2   = s2 > 0.0 ? sqrt(s2) : 1.0
        sc.safe_v[s] = p1 * (1.0 - nu) + (diff / s2) * nu
    end
end

function _safe_rank_min_desc!(sc::_ScratchSAFE, n_win::Int)
    sortperm!(view(sc.sort_idx, 1:n_win), view(sc.safe_v, 1:n_win), rev=true)
    i = 1
    @inbounds while i <= n_win
        j = i
        while j < n_win && sc.safe_v[sc.sort_idx[j+1]] == sc.safe_v[sc.sort_idx[j]]
            j += 1
        end
        for r in i:j; sc.rank_v[sc.sort_idx[r]] = i; end
        i = j + 1
    end
end

function _safe_window!(sc::_ScratchSAFE, haps::BitMatrix, lo::Int, n_win::Int, n_hap::Int)
    _safe_fill_hap_f!(sc, haps, lo, n_win, n_hap)
    _safe_haf_and_H!(sc, n_win, n_hap)
    haf_total = sum(sc.haf)
    n_u = _safe_n_unique_haf(sc.haf, sc.sort_buf, n_hap)
    _safe_compute_K!(sc, n_win, n_hap)
    _safe_scores!(sc, n_win, n_hap, haf_total, n_u)
    _safe_rank_min_desc!(sc, n_win)
    return haf_total, n_u
end

@inline function _isafe_psi_element(
    haf_j      :: Vector{Float64},
    carriers   :: Vector{Int},
    n_carriers :: Int,
    haf_sum_j  :: Float64,
    n_unique_j :: Int,
    freq_i     :: Float64,
    sort_buf   :: Vector{Float64},
)::Float64
    (n_carriers == 0 || haf_sum_j == 0.0) && return 0.0
    phi = 0.0
    @inbounds for ii in 1:n_carriers
        c = carriers[ii]
        phi         += haf_j[c]
        sort_buf[ii] = haf_j[c]
    end
    phi /= haf_sum_j
    sort!(view(sort_buf, 1:n_carriers))
    k = 1
    @inbounds for ii in 2:n_carriers
        sort_buf[ii] != sort_buf[ii-1] && (k += 1)
    end
    kappa  = k / n_unique_j
    sigma2 = freq_i * (1.0 - freq_i)
    sigma  = sigma2 > 0.0 ? sqrt(sigma2) : 1.0
    return max(0.0, (phi - kappa) / sigma)
end

function _isafe_build_psi(
    haps_f      :: BitMatrix,
    all_haf     :: Vector{Vector{Float64}},
    all_haf_sum :: Vector{Float64},
    all_n_uniq  :: Vector{Int},
    cand_ord    :: Vector{Int},
    n_hap       :: Int,
)::Matrix{Float64}
    n_cand    = length(cand_ord)
    n_windows = length(all_haf)
    Psi       = zeros(Float64, n_cand, n_windows)
    sort_buf  = Vector{Float64}(undef, n_hap)
    @inbounds for i in 1:n_cand
        carriers = findall(view(haps_f, :, cand_ord[i]))
        n_c      = length(carriers)
        freq_i   = n_c / n_hap
        for w in 1:n_windows
            Psi[i, w] = _isafe_psi_element(
                all_haf[w], carriers, n_c,
                all_haf_sum[w], all_n_uniq[w],
                freq_i, sort_buf,
            )
        end
    end
    return Psi
end

"""
    isafe(haps, pos; window=300, step=150, top_k=1, max_rank=15,
          max_freq=1.0, min_region_size_bp=49_000, min_region_size_ps=300)
          -> Vector{Float64}

Compute iSAFE or SAFE scores for a 1–5 Mb candidate region.

Designed for a single pre-extracted sweep window, not genome-wide scanning.

# Arguments
- `haps::BitMatrix`             — `(n_haps, n_sites)`, `true` = derived allele
- `pos::AbstractVector{<:Real}` — physical positions (bp), length `n_sites`

# Keyword arguments
- `window=300`                — sliding-window size in SNPs (iSAFE mode)
- `step=150`                  — step between windows in SNPs
- `top_k=1`                   — tier-1 candidates per window
- `max_rank=15`               — tier-1 + tier-2 candidates per window
- `max_freq=1.0`              — sites with DAF ≥ max_freq receive `NaN`
- `min_region_size_bp=49_000` — span below which SAFE is used instead
- `min_region_size_ps=300`    — SNP count below which SAFE is used instead

# Returns
`DataFrame` with columns `positions` (physical position), `daf` (derived allele
frequency), and `isafe` (score), sorted by position.  Monomorphic/fixed sites and
sites with `daf >= max_freq` are excluded.  SAFE mode scores all polymorphic sites;
iSAFE mode scores only tier-1/tier-2 candidates.
"""
function isafe(
    haps :: BitMatrix,
    pos  :: AbstractVector{<:Real};
    window             :: Int     = 300,
    step               :: Int     = 150,
    top_k              :: Int     = 1,
    max_rank           :: Int     = 15,
    max_freq           :: Float64 = 1.0,
    min_region_size_bp :: Int     = 49_000,
    min_region_size_ps :: Int     = 300,
)
    _empty_df() = DataFrame(positions=eltype(pos)[], daf=Float64[], isafe=Float64[],
                             ordinal_pos=Int[], tier=Int[])

    n_hap, n_sites = size(haps)
    length(pos) == n_sites || throw(ArgumentError("pos length must equal n_sites"))
    n_sites == 0 && return _empty_df()

    filt_idx = Int[]
    @inbounds for s in 1:n_sites
        n1 = 0
        for j in 1:n_hap; n1 += haps[j, s]; end
        f = n1 / n_hap
        f * (1.0 - f) > 0.0 && push!(filt_idx, s)
    end
    isempty(filt_idx) && return _empty_df()

    n_snps = length(filt_idx)
    haps_f = BitMatrix(undef, n_hap, n_snps)
    @inbounds for (s_new, s_old) in enumerate(filt_idx)
        for j in 1:n_hap
            haps_f[j, s_new] = haps[j, s_old]
        end
    end
    pos_f = pos[filt_idx]
    span  = n_snps > 1 ? Float64(pos_f[end] - pos_f[1]) : 0.0

    positions_out = eltype(pos)[]
    daf_out       = Float64[]
    scores_out    = Float64[]
    ordpos_out    = Int[]
    tier_out      = Int[]

    # SAFE branch
    if n_snps <= min_region_size_ps || span < min_region_size_bp
        sc = _ScratchSAFE(n_hap, n_snps)
        _safe_window!(sc, haps_f, 1, n_snps, n_hap)
        @inbounds for s in 1:n_snps
            sc.freq_v[s] < max_freq || continue
            push!(positions_out, pos_f[s])
            push!(daf_out,       sc.freq_v[s])
            push!(scores_out,    sc.safe_v[s])
            push!(ordpos_out,    s - 1)   # 0-based ordinal into filtered array
            push!(tier_out,      0)       # no sliding-window tier for SAFE
        end
        return sort!(DataFrame(positions=positions_out, daf=daf_out, isafe=scores_out,
                               ordinal_pos=ordpos_out, tier=tier_out), :positions)
    end

    # iSAFE branch
    wins      = _safe_rolling_windows(n_snps, window, step)
    n_windows = length(wins)
    n_windows == 0 && return _empty_df()

    sc          = _ScratchSAFE(n_hap, window)
    all_haf     = [Vector{Float64}(undef, n_hap) for _ in 1:n_windows]
    all_haf_sum = Vector{Float64}(undef, n_windows)
    all_n_uniq  = Vector{Int}(undef, n_windows)
    cand_k1     = Set{Int}()
    cand_k2     = Set{Int}()

    for (w, (lo, hi)) in enumerate(wins)
        n_win = hi - lo + 1
        haf_total, n_u = _safe_window!(sc, haps_f, lo, n_win, n_hap)
        copyto!(all_haf[w], sc.haf)
        all_haf_sum[w] = haf_total
        all_n_uniq[w]  = n_u
        # Take exactly top_k / max_rank SNPs per window by SAFE score (matching
        # Python's head(k) semantics, not rank ≤ k which inflates on ties).
        @inbounds for i in 1:min(top_k, n_win)
            push!(cand_k1, lo + sc.sort_idx[i] - 1)
        end
        @inbounds for i in 1:min(max_rank, n_win)
            push!(cand_k2, lo + sc.sort_idx[i] - 1)
        end
    end

    ord_k1 = sort!(collect(cand_k1))
    ord_k2 = sort!(collect(setdiff(cand_k2, cand_k1)))
    isempty(ord_k1) && return _empty_df()

    Psi1       = _isafe_build_psi(haps_f, all_haf, all_haf_sum, all_n_uniq, ord_k1, n_hap)
    psi1_total = sum(Psi1)
    alpha      = psi1_total > 0.0 ?
                 vec(sum(Psi1, dims=1)) ./ psi1_total :
                 fill(1.0 / n_windows, n_windows)

    @inbounds for (i, ord) in enumerate(ord_k1)
        freq_s = count(view(haps_f, :, ord)) / n_hap
        freq_s < max_freq || continue
        score = 0.0
        for w in 1:n_windows; score += Psi1[i, w] * alpha[w]; end
        push!(positions_out, pos_f[ord])
        push!(daf_out,       freq_s)
        push!(scores_out,    score)
        push!(ordpos_out,    ord - 1)   # 0-based ordinal into filtered array
        push!(tier_out,      1)
    end

    if !isempty(ord_k2)
        Psi2 = _isafe_build_psi(haps_f, all_haf, all_haf_sum, all_n_uniq, ord_k2, n_hap)
        @inbounds for (i, ord) in enumerate(ord_k2)
            freq_s = count(view(haps_f, :, ord)) / n_hap
            freq_s < max_freq || continue
            score = 0.0
            for w in 1:n_windows; score += Psi2[i, w] * alpha[w]; end
            push!(positions_out, pos_f[ord])
            push!(daf_out,       freq_s)
            push!(scores_out,    score)
            push!(ordpos_out,    ord - 1)   # 0-based ordinal into filtered array
            push!(tier_out,      2)
        end
    end

    return sort!(DataFrame(positions=positions_out, daf=daf_out, isafe=scores_out,
                           ordinal_pos=ordpos_out, tier=tier_out), :positions)
end
