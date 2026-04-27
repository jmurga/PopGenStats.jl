# Tests for omega / r2_matrix (Kim & Nielsen 2004, Kelly's ZnS)
#
# Correctness strategy:
#   1. omega numerical accuracy on random data; cross-validated against r2_matrix.
#   2. Trivial cases: all-correlated, all-uncorrelated, edge sizes.
#   3. MAF filtering removes monomorphic and rare sites.
#   4. r2_matrix shape, symmetry, and known values.
#   5. omega_scan shape/NaN contract (bp-window API).
#   6. Real-data correctness on yri_chr1_polarized_giab.vcf.gz (first 5000 sites).

using Test
using Random
using LinearAlgebra: diag
using PopGenStats

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

function rand_haps(rng, n_hap, n_sites, p=0.5)
    BitMatrix(rand(rng, n_hap, n_sites) .< p)
end

# ---------------------------------------------------------------------------
# omega: numerical accuracy (cross-validated against r2_matrix)
# ---------------------------------------------------------------------------

@testset "omega numerical accuracy" begin
    rng = MersenneTwister(42)
    for (n_hap, n_sites) in [(20, 10), (50, 30), (100, 60)]
        haps = rand_haps(rng, n_hap, n_sites)
        zns, om = omega(haps; min_maf=0.0, min_snps=6, use_float32=false)
        R = r2_matrix(haps; min_maf=0.0, use_float32=false)
        S = size(R, 1)
        if S >= 6
            total_r2   = sum(R[i,j] for j in 1:S for i in 1:j-1)
            zns_from_R = total_r2 / (S*(S-1)/2)
            @test zns ≈ zns_from_R atol=1e-10
        end
        @test isfinite(zns) && 0.0 ≤ zns ≤ 1.0
        @test isfinite(om)  && om ≥ 0.0
    end
end

@testset "omega float32 vs float64 precision" begin
    rng = MersenneTwister(7)
    haps = rand_haps(rng, 40, 20)
    zns64, om64 = omega(haps; use_float32=false)
    zns32, om32 = omega(haps; use_float32=true)
    @test isnan(zns64) == isnan(zns32)
    if !isnan(zns64)
        @test zns64 ≈ zns32 atol=1e-4
        @test om64  ≈ om32  atol=1e-4
    end
end

# ---------------------------------------------------------------------------
# Known-value: all SNPs perfectly correlated → ZnS = 1, ω = 1
# ---------------------------------------------------------------------------

@testset "perfect correlation: ZnS=1, omega=1" begin
    n_hap   = 10
    n_sites = 8
    haps = falses(n_hap, n_sites)
    haps[1:5, :] .= true

    zns, om = omega(haps; min_maf=0.0, min_snps=6)
    @test zns ≈ 1.0 atol=1e-12
    @test om  ≈ 1.0 atol=1e-12
end

# ---------------------------------------------------------------------------
# Known-value: sparse LD matrix with exact analytic answer
# ---------------------------------------------------------------------------

@testset "sparse LD: exact ZnS=0.2, omega_max=0.0" begin
    # 4 haplotypes, 6 SNPs.  3 complementary pairs: (col1,col6), (col2,col5),
    # (col3,col4), each r²=1; every other pair r²=0.
    # ZnS = 3/C(6,2) = 0.2; omega_max = 0 (numerator = 0 at l=3).
    haps = BitMatrix([
        1 1 1 0 0 0;
        1 0 0 1 1 0;
        0 1 0 1 0 1;
        0 0 1 0 1 1;
    ])

    zns, om = omega(haps; min_maf=0.0, min_snps=6)
    @test zns ≈ 0.2  atol=1e-12
    @test om  ≈ 0.0  atol=1e-12
end

# ---------------------------------------------------------------------------
# Edge cases: too few SNPs
# ---------------------------------------------------------------------------

@testset "fewer than min_snps → (NaN, NaN)" begin
    rng = MersenneTwister(1)
    haps = rand_haps(rng, 10, 4)
    zns, om = omega(haps; min_snps=6)
    @test isnan(zns) && isnan(om)
end

@testset "exactly min_snps sites → numeric result" begin
    rng = MersenneTwister(2)
    haps = rand_haps(rng, 20, 10)
    zns, om = omega(haps; min_maf=0.0, min_snps=6)
    @test !isnan(zns)
    @test !isnan(om)
end

# ---------------------------------------------------------------------------
# MAF filter removes sites
# ---------------------------------------------------------------------------

@testset "MAF filter excludes rare sites" begin
    n_hap = 100
    haps = falses(n_hap, 10)
    haps[1:50, 1:8] .= true   # 8 common sites (MAF=0.5)
    haps[1:1,  9:10] .= true  # 2 rare sites   (MAF=0.01)

    zns_no_filter, om_no_filter = omega(haps; min_maf=0.00, min_snps=6)
    zns_filtered,  om_filtered  = omega(haps; min_maf=0.05, min_snps=6)
    @test !isnan(zns_filtered)
    @test !isnan(zns_no_filter)

    # r2_matrix with MAF filter should have only 8 sites
    R = r2_matrix(haps; min_maf=0.05)
    @test size(R, 1) == 8
end

# ---------------------------------------------------------------------------
# r2_matrix: shape, symmetry, diagonal, known values
# ---------------------------------------------------------------------------

@testset "r2_matrix: perfect correlation" begin
    n_hap = 10; n_sites = 4
    haps = falses(n_hap, n_sites)
    haps[1:5, :] .= true

    R = r2_matrix(haps; min_maf=0.0)
    @test size(R) == (4, 4)
    @test R ≈ R'
    for j in 1:4, i in 1:j
        @test R[i, j] ≈ 1.0 atol=1e-12
    end
end

@testset "r2_matrix: known sparse structure" begin
    haps = BitMatrix([
        1 1 1 0 0 0;
        1 0 0 1 1 0;
        0 1 0 1 0 1;
        0 0 1 0 1 1;
    ])
    R = r2_matrix(haps; min_maf=0.0)
    @test size(R) == (6, 6)
    @test R ≈ R'
    @test R[1, 6] ≈ 1.0 atol=1e-12
    @test R[2, 5] ≈ 1.0 atol=1e-12
    @test R[3, 4] ≈ 1.0 atol=1e-12
    S = 6
    total_r2   = sum(R[i,j] for j in 1:S for i in 1:j-1)
    zns_from_R = total_r2 / (S*(S-1)/2)
    zns_omega, _ = omega(haps; min_maf=0.0, min_snps=6)
    @test zns_from_R ≈ zns_omega atol=1e-12
end

@testset "r2_matrix: empty on all-filtered input" begin
    haps = falses(10, 5)
    haps[1:1, :] .= true   # MAF=0.1 < 0.2 threshold
    R = r2_matrix(haps; min_maf=0.2)
    @test size(R) == (0, 0)
end

@testset "r2_matrix: symmetry and diagonal" begin
    rng = MersenneTwister(55)
    haps = rand_haps(rng, 30, 15)
    R = r2_matrix(haps; use_float32=false)
    @test R ≈ R'
    @test all(R[i,i] ≈ 1.0 for i in 1:size(R,1))
    @test all(0.0 ≤ R[i,j] ≤ 1.0 for j in 1:size(R,2) for i in 1:j)
end

@testset "r2_matrix: float32 vs float64 agree" begin
    rng = MersenneTwister(55)
    haps = rand_haps(rng, 30, 15)
    R64 = r2_matrix(haps; use_float32=false)
    R32 = r2_matrix(haps; use_float32=true)
    @test size(R64) == size(R32)
    for j in 1:size(R64,2), i in 1:j
        @test R64[i,j] ≈ R32[i,j] atol=1e-4
    end
end

@testset "omega consistent with r2_matrix" begin
    rng = MersenneTwister(42)
    for (n_hap, n_sites) in [(20, 10), (50, 30)]
        haps = rand_haps(rng, n_hap, n_sites)
        R = r2_matrix(haps; min_maf=0.0, use_float32=false)
        S = size(R, 1)
        S < 6 && continue
        total_r2   = sum(R[i,j] for j in 1:S for i in 1:j-1)
        zns_from_R = total_r2 / (S*(S-1)/2)
        zns_omega, _ = omega(haps; min_maf=0.0, min_snps=6, use_float32=false)
        @test zns_from_R ≈ zns_omega atol=1e-10
    end
end

# ---------------------------------------------------------------------------
# omega_scan: bp-window API — shape and NaN contract
# ---------------------------------------------------------------------------

@testset "omega_scan: output shape and NaN" begin
    rng   = MersenneTwister(99)
    n_hap = 40; n_sites = 30
    haps  = rand_haps(rng, n_hap, n_sites)
    pos   = Float64.(1:n_sites) .* 1000.0    # 1 kb spacing
    res   = omega_scan(haps, pos; win_bp=5000.0, step_bp=1000.0,
                       min_maf=0.0, min_snps=6)

    n_grid = length(res.grid_pos)
    @test length(res.omega_max) == n_grid
    @test length(res.zns)       == n_grid
    @test all(x -> isnan(x) || isfinite(x), res.omega_max)
    @test all(x -> isnan(x) || isfinite(x), res.zns)
end

@testset "omega_scan: pos length mismatch throws" begin
    haps = falses(10, 5)
    pos  = Float64.(1:5) .* 1000.0
    @test_throws ArgumentError omega_scan(haps, Float64.(1:6) .* 1000.0)
end

@testset "omega_scan: min_snps → NaN when window too small" begin
    rng  = MersenneTwister(1)
    haps = rand_haps(rng, 10, 20)
    pos  = Float64.(1:20) .* 1000.0    # 1 kb spacing; win_bp=2kb → ≤4 SNPs/window
    res  = omega_scan(haps, pos; win_bp=2000.0, step_bp=1000.0,
                      min_maf=0.0, min_snps=50)
    @test all(isnan, res.omega_max)
    @test all(isnan, res.zns)
end

@testset "omega_scan: grid_pos coverage" begin
    rng   = MersenneTwister(7)
    n_hap = 20; n_sites = 50
    haps  = rand_haps(rng, n_hap, n_sites)
    pos   = Float64.(1:n_sites) .* 500.0    # 0.5 kb spacing
    step  = 500.0
    res   = omega_scan(haps, pos; win_bp=3000.0, step_bp=step,
                       min_maf=0.0, min_snps=6)
    @test res.grid_pos[1] ≈ pos[1]
    @test res.grid_pos[end] ≤ pos[end] + step
    @test all(diff(res.grid_pos) .≈ step)
end

# ---------------------------------------------------------------------------
# Real-data correctness: yri_chr1_polarized_giab.vcf.gz, first 5000 sites
# ---------------------------------------------------------------------------

@testset "omega + r2_matrix on real data (yri_chr1, 5000 sites)" begin
    vcf = joinpath(@__DIR__, "..", "data", "yri_chr1_polarized_giab.vcf.gz")
    if isfile(vcf)
        hap, pos, cm = read_vcf(vcf)
        h1 = hap[:, 1:5000]
        p1 = pos[1:5000]

        zns, om = omega(h1; min_maf=0.0, min_snps=6)
        @test isfinite(zns) && 0.0 ≤ zns ≤ 1.0
        @test isfinite(om)  && om ≥ 0.0

        R = r2_matrix(h1; min_maf=0.0)
        S = size(R, 1)
        @test S ≤ 5000
        @test R ≈ R'
        @test all(R[i,i] ≈ 1.0 for i in 1:S)

        total_r2   = sum(R[i,j] for j in 1:S for i in 1:j-1)
        zns_from_R = total_r2 / (S*(S-1)/2)
        @test zns ≈ zns_from_R atol=1e-8

        res = omega_scan(h1, p1; win_bp=50_000.0, step_bp=10_000.0,
                         min_maf=0.0, min_snps=6)
        n_grid = length(res.grid_pos)
        @test length(res.omega_max) == n_grid
        @test length(res.zns)       == n_grid
        @test all(x -> isnan(x) || isfinite(x), res.omega_max)
        @test all(x -> isnan(x) || isfinite(x), res.zns)
    else
        @warn "Skipping real-data test: $vcf not found"
    end
end
