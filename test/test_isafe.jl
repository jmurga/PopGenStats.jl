using Test
using Random
using Statistics
using DataFrames
using PopGenStats
using PopGenStats: _ScratchSAFE, _safe_rolling_windows, _safe_fill_hap_f!,
                   _safe_haf_and_H!, _safe_n_unique_haf, _safe_compute_K!,
                   _safe_scores!, _safe_rank_min_desc!, _safe_window!,
                   _isafe_psi_element, _isafe_build_psi

# ---------------------------------------------------------------------------
# HAF correctness: HAF[j] = Σ_s hap[j,s]*cnt[s]
# ---------------------------------------------------------------------------

@testset "HAF computation" begin
    rng  = MersenneTwister(1)
    haps = BitMatrix(rand(rng, Bool, 20, 30))   # 20 hap, 30 sites
    n_hap, n_win = size(haps)

    sc = _ScratchSAFE(n_hap, n_win)
    _safe_fill_hap_f!(sc, haps, 1, n_win, n_hap)
    _safe_haf_and_H!(sc, n_win, n_hap)

    # Naive reference: HAF[j] = (hap * hap')[j, :] summed = hap * cnt
    hap_f = Float64.(haps)
    cnt   = vec(sum(hap_f, dims=1))
    haf_ref = hap_f * cnt

    @test sc.haf ≈ haf_ref atol=1e-10
end

# ---------------------------------------------------------------------------
# H correctness: H[s] = Σ_{j: hap[j,s]=1} HAF[j]
# ---------------------------------------------------------------------------

@testset "H computation" begin
    rng  = MersenneTwister(2)
    haps = BitMatrix(rand(rng, Bool, 15, 20))
    n_hap, n_win = size(haps)

    sc = _ScratchSAFE(n_hap, n_win)
    _safe_fill_hap_f!(sc, haps, 1, n_win, n_hap)
    _safe_haf_and_H!(sc, n_win, n_hap)

    # Naive H: for each site s, sum HAF over carriers
    hap_f   = Float64.(haps)
    cnt     = vec(sum(hap_f, dims=1))
    haf_ref = hap_f * cnt
    H_ref   = vec(hap_f' * haf_ref)

    @test view(sc.H, 1:n_win) ≈ H_ref atol=1e-10
end

# ---------------------------------------------------------------------------
# K correctness: distinct HAF values among carriers per site
# ---------------------------------------------------------------------------

@testset "K computation" begin
    rng  = MersenneTwister(3)
    haps = BitMatrix(rand(rng, Bool, 10, 8))
    n_hap, n_win = size(haps)

    sc = _ScratchSAFE(n_hap, n_win)
    _safe_fill_hap_f!(sc, haps, 1, n_win, n_hap)
    _safe_haf_and_H!(sc, n_win, n_hap)
    _safe_n_unique_haf(sc.haf, sc.sort_buf, n_hap)   # primes sort_buf; K uses it separately
    _safe_compute_K!(sc, n_win, n_hap)

    hap_f   = Float64.(haps)
    cnt     = vec(sum(hap_f, dims=1))
    haf_ref = hap_f * cnt

    for s in 1:n_win
        carriers = findall(haps[:, s])
        K_ref    = length(unique(haf_ref[carriers]))
        @test sc.K[s] == K_ref
    end
end

# ---------------------------------------------------------------------------
# n_unique_haf correctness
# ---------------------------------------------------------------------------

@testset "n_unique_haf" begin
    haf      = [1.0, 2.0, 1.0, 3.0, 2.0]
    sort_buf = zeros(5)
    @test _safe_n_unique_haf(haf, sort_buf, 5) == 3

    haf2     = fill(5.0, 6)
    sort_buf2 = zeros(6)
    @test _safe_n_unique_haf(haf2, sort_buf2, 6) == 1
end

# ---------------------------------------------------------------------------
# Min-rank descending: ties share the minimum rank
# ---------------------------------------------------------------------------

@testset "rank_min_desc" begin
    n_win = 5
    sc = _ScratchSAFE(4, n_win)
    sc.safe_v[1] = 3.0
    sc.safe_v[2] = 5.0
    sc.safe_v[3] = 5.0
    sc.safe_v[4] = 1.0
    sc.safe_v[5] = 3.0
    _safe_rank_min_desc!(sc, n_win)
    # Sorted descending: 5,5,3,3,1 → ranks 1,1,3,3,5
    @test sc.rank_v[2] == 1
    @test sc.rank_v[3] == 1
    @test sc.rank_v[1] == 3
    @test sc.rank_v[5] == 3
    @test sc.rank_v[4] == 5
end

# ---------------------------------------------------------------------------
# Rolling windows: only full windows generated
# ---------------------------------------------------------------------------

@testset "rolling windows" begin
    # (7,10) excluded: lo+3=10 is not < n_snps=10 (Python: w_end=10=total_variant_count → break)
    wins = _safe_rolling_windows(10, 4, 2)
    @test wins == [(1,4), (3,6), (5,8)]

    # lo+4=5 is not < n_snps=5 → no window (Python also returns empty for this case)
    wins2 = _safe_rolling_windows(5, 5, 3)
    @test isempty(wins2)

    # Region too small
    wins3 = _safe_rolling_windows(3, 5, 2)
    @test isempty(wins3)
end

# ---------------------------------------------------------------------------
# SAFE branch triggered for small regions
# ---------------------------------------------------------------------------

@testset "SAFE vs iSAFE branch selection" begin
    rng  = MersenneTwister(7)
    haps = BitMatrix(rand(rng, Bool, 50, 200))
    pos  = collect(1:200) .* 1000   # 199 kb span → SAFE (< 49 000 is false here; 199k > 49k)
    # 200 snps > 300? No → triggers SAFE (n_snps <= 300)
    scores = isafe(haps, pos)
    @test scores isa DataFrame
    @test hasproperty(scores, :positions)
    @test hasproperty(scores, :daf)
    @test hasproperty(scores, :isafe)
    @test nrow(scores) > 0   # some polymorphic sites scored
    @test nrow(scores) <= 200
end

# ---------------------------------------------------------------------------
# iSAFE branch: smoke test — shape, finite non-NaN values
# ---------------------------------------------------------------------------

@testset "iSAFE smoke test" begin
    rng  = MersenneTwister(42)
    haps = BitMatrix(rand(rng, Bool, 100, 800))
    pos  = collect(1:800) .* 6250   # 5 Mb span, 800 SNPs → iSAFE
    scores = isafe(haps, pos)
    @test scores isa DataFrame
    @test nrow(scores) > 0
    @test all(isfinite, scores.isafe)
    # iSAFE mode: only a fraction of sites scored
    @test nrow(scores) < 800
end

# ---------------------------------------------------------------------------
# Monomorphic / fixed sites excluded from output
# ---------------------------------------------------------------------------

@testset "monomorphic and fixed sites excluded" begin
    haps = falses(10, 5)
    haps[:, 2] .= true    # fixed derived
    haps[1, 3] = true     # polymorphic
    haps[1, 4] = true
    haps[2, 4] = true
    pos    = collect(1:5) .* 10_000
    scores = isafe(haps, pos)
    # sites 1, 2, 5 are monomorphic/fixed → not in output
    @test 10_000 ∉ scores.positions   # all-zero col
    @test 20_000 ∉ scores.positions   # all-one col (fixed)
    # sites 3 and 4 are polymorphic → at least one should appear
    @test 30_000 ∈ scores.positions || 40_000 ∈ scores.positions
end

# ---------------------------------------------------------------------------
# max_freq filter
# ---------------------------------------------------------------------------

@testset "max_freq filter" begin
    rng  = MersenneTwister(9)
    haps = BitMatrix(rand(rng, Bool, 20, 50))
    pos  = collect(1:50) .* 2000
    # With max_freq=0.5: sites with freq >= 0.5 excluded
    scores_full     = isafe(haps, pos; max_freq=1.0)
    scores_filtered = isafe(haps, pos; max_freq=0.5)
    @test nrow(scores_filtered) <= nrow(scores_full)
    @test all(scores_filtered.daf .< 0.5)
end

# ---------------------------------------------------------------------------
# SAFE scores: manual cross-check on a tiny matrix
# ---------------------------------------------------------------------------

@testset "SAFE scores — tiny matrix" begin
    # 4 haplotypes, 3 sites. All sites polymorphic.
    # hap: rows=haps, cols=sites
    haps = BitMatrix([
        1 0 1;
        1 1 0;
        0 1 1;
        0 0 0
    ])
    n_hap, n_win = 4, 3
    pos = [1, 2, 3] .* 10_000

    sc = _ScratchSAFE(n_hap, n_win)
    _safe_fill_hap_f!(sc, haps, 1, n_win, n_hap)
    _safe_haf_and_H!(sc, n_win, n_hap)

    # Manual HAF check
    # cnt = [2, 2, 2]
    # HAF[1] = 1*2 + 0*2 + 1*2 = 4
    # HAF[2] = 1*2 + 1*2 + 0*2 = 4
    # HAF[3] = 0*2 + 1*2 + 1*2 = 4
    # HAF[4] = 0 + 0 + 0 = 0
    @test sc.haf ≈ [4.0, 4.0, 4.0, 0.0] atol=1e-10

    # H[s] = sum of HAF for carriers
    # H[1]: carriers {1,2} → 4+4 = 8
    # H[2]: carriers {2,3} → 4+4 = 8
    # H[3]: carriers {1,3} → 4+4 = 8
    @test view(sc.H, 1:3) ≈ [8.0, 8.0, 8.0] atol=1e-10

    # Run full SAFE via isafe (SAFE branch: 3 snps <= 300)
    scores = isafe(haps, pos)
    @test scores isa DataFrame
    @test nrow(scores) == 3   # all 3 sites polymorphic
    @test all(isfinite, scores.isafe)
    @test sort(scores.positions) == [10_000, 20_000, 30_000]
end
