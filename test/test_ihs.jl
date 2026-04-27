# Tests for iHS / EHH computation
#
# Correctness strategy:
#   1. Analytic examples — small haplotype matrices with hand-computed EHH/iHH values.
#   2. Symmetry checks — swapping allele labels negates iHS.
#   3. Smoke test on the YRI VCF — checks shape, NaN fraction, score range.
#
# TODO: add a numerical comparison against scikit-allel once a Python bridge is set up.

using Test
using Statistics
using PopGenStats

# Re-export internals for unit testing
using PopGenStats: _Scratch, _partition_run!, _ehh, _compute_ihh!

# ---------------------------------------------------------------------------
# _partition_run!
# ---------------------------------------------------------------------------

@testset "_partition_run!" begin
    s    = _Scratch(5)
    order = s.order
    buf0  = s.buf0
    buf1  = s.buf1
    order .= [1, 2, 3, 4, 5]

    # haps[i, j] = (i in {2, 4}) — haplotypes 2 and 4 carry the derived allele
    haps = falses(5, 1)
    haps[2, 1] = true
    haps[4, 1] = true

    nz = _partition_run!(order, buf0, buf1, 1, 5, haps, 1)
    @test nz == 3                         # three 0-allele haps
    @test Set(order[1:3]) == Set([1,3,5]) # 0-allele haps first
    @test Set(order[4:5]) == Set([2,4])   # 1-allele haps after
end

# ---------------------------------------------------------------------------
# _ehh
# ---------------------------------------------------------------------------

@testset "_ehh" begin
    # Two identical haplotypes → EHH = 1
    cuts = [1, 3]; n_cuts = 2
    @test _ehh(cuts, n_cuts, 2) ≈ 1.0

    # Two distinct haplotypes (two singletons) → EHH = 0
    cuts = [1, 2, 3]; n_cuts = 3
    @test _ehh(cuts, n_cuts, 2) ≈ 0.0

    # Three haps: one pair + one singleton → EHH = 2/(3*2) = 1/3
    cuts = [1, 3, 4]; n_cuts = 3
    @test _ehh(cuts, n_cuts, 3) ≈ 1/3

    # Single haplotype → NaN
    cuts = [1, 2]; n_cuts = 2
    @test isnan(_ehh(cuts, n_cuts, 1))
end

# ---------------------------------------------------------------------------
# _compute_ihh! — analytic example
# ---------------------------------------------------------------------------
#
# 4 haplotypes, 5 sites, equal cM gaps of 0.1
#
#  site:   1   2   3   4   5
#  hap1:   1   0   0   0   0    ─┐ allele-1 group: identical at all sites
#  hap2:   1   0   0   0   0    ─┘  → EHH = 1 everywhere going right
#  hap3:   0   1   0   0   0    ─┐ allele-0 group: identical at all sites
#  hap4:   0   1   0   0   0    ─┘  → EHH = 1 everywhere going right
#
# From focal site 1, going RIGHT (include_edges=true):
#   j=2: EHH=1, ihh += 0.1*(1+1)/2 = 0.1
#   j=3: EHH=1, ihh += 0.1          = 0.1
#   j=4: EHH=1, ihh += 0.1          = 0.1
#   j=5: EHH=1, ihh += 0.1          = 0.1
#   → iHH = 0.4
#
# Going LEFT from focal site 1: immediately out of bounds → iHH = 0 (include_edges=true)
# iHS = log(0.4 / 0.4) = 0

@testset "_compute_ihh! — identical groups" begin
    haps = falses(4, 5)
    haps[1, 1] = true;  haps[2, 1] = true   # focal allele 1
    # both allele-1 haps are all-zero elsewhere → identical → EHH=1 right

    cm  = collect(0.0:0.1:0.4)   # [0, 0.1, 0.2, 0.3, 0.4]
    pos = collect(0.0:1e4:4e4)
    gaps = diff(cm)               # [0.1, 0.1, 0.1, 0.1]

    group1 = [1, 2]
    s = _Scratch(4)

    ihh_r = _compute_ihh!(s, haps, group1, 1, +1, gaps, 0.05, true)
    @test ihh_r ≈ 0.4 atol=1e-12

    ihh_l = _compute_ihh!(s, haps, group1, 1, -1, gaps, 0.05, true)
    @test ihh_l ≈ 0.0 atol=1e-12  # no sites to the left of site 1
end

# ---------------------------------------------------------------------------
# _compute_ihh! — split example
# ---------------------------------------------------------------------------
#
# Allele-1 group {hap1, hap2}, focal = site 2, going RIGHT:
#
#  site:   1   2   3   4   5
#  hap1:   0   1   0   0   0    ─┐ same at site 2 and 3, differ at site 4
#  hap2:   0   1   0   1   0    ─┘
#
# EHH at site 3: both hap1,hap2 have 0 at site 3 → no split → EHH = 1
# EHH at site 4: hap1=0, hap2=1 → split → EHH = 0
#   ihh += 0.1*(1+1)/2 + 0.1*(1+0)/2 = 0.1 + 0.05 = 0.15; then 0 < 0.05 → stop

@testset "_compute_ihh! — split mid-scan" begin
    haps = falses(2, 5)
    haps[1, 2] = true;  haps[2, 2] = true   # focal: both carry derived allele
    haps[2, 4] = true                         # hap2 diverges at site 4

    cm   = collect(0.0:0.1:0.4)
    gaps = diff(cm)

    group = [1, 2]
    s = _Scratch(2)

    ihh = _compute_ihh!(s, haps, group, 2, +1, gaps, 0.05, false)
    @test ihh ≈ 0.15 atol=1e-12
end

# ---------------------------------------------------------------------------
# ihs — symmetry: swapping allele labels negates the score
# ---------------------------------------------------------------------------

@testset "ihs allele-swap symmetry" begin
    # 10 haplotypes, 9 sites; hap 1-3 carry long derived haplotype
    haps = falses(10, 9)
    for h in 1:3
        haps[h, 5] = true   # derived allele at focal site (site 5)
    end
    # haps 1-3 are identical throughout → long iHH for allele 1
    # haps 4-10 have derived at site 5 = false (ancestral)
    # Also make haps 4-6 differ from 7-10 at some sites so allele-0 EHH < 1
    haps[4, 2] = true;  haps[5, 2] = true;  haps[6, 2] = true
    # haps 7-10 remain all-zero

    pos  = collect(1.0:1e4:9e4)
    cm   = collect(0.0:0.1:0.8)

    scores_orig = ihs(haps, pos, cm; min_maf=0.05, min_ehh=0.05, include_edges=true)

    # Flip allele labels at every site → iHS signs should negate
    haps_flip = .~haps
    scores_flip = ihs(haps_flip, pos, cm; min_maf=0.05, min_ehh=0.05, include_edges=true)

    for k in eachindex(scores_orig)
        if !isnan(scores_orig[k]) && !isnan(scores_flip[k])
            @test scores_orig[k] ≈ -scores_flip[k] atol=1e-10
        end
    end
end

# ---------------------------------------------------------------------------
# ihs — smoke test on the real YRI VCF
# ---------------------------------------------------------------------------

@testset "ihs smoke test (YRI chr22)" begin
    vcf = joinpath(@__DIR__, "..", "data", "yri_chr22_polarized_giab.vcf.gz")
    isfile(vcf) || @warn "YRI VCF not found, skipping smoke test"
    isfile(vcf) || return

    haps, pos, cm = read_vcf(vcf)

    @test size(haps, 1) == 216    # 108 diploid YRI samples
    @test size(haps, 2) > 100_000

    scores = ihs(haps, pos, cm; min_maf=0.05, min_ehh=0.05)

    n_valid = count(!isnan, scores)
    @test n_valid > 0
    # Expect a reasonable fraction of sites to receive a score
    @test n_valid / length(scores) > 0.01

    valid = filter(!isnan, scores)
    @test all(isfinite, valid)
    # Scores should be centred near zero without standardisation
    @test abs(median(valid)) < 2.0
end
