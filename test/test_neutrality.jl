using Test, PopGenStats

# 10 haplotypes, 6 segregating sites.
# Allele counts (2×6): row1=ancestral, row2=derived
# Sites: (7,3),(7,3),(7,3),(8,2),(8,2),(8,2)
const _HAP = BitMatrix([
    1 0 0 1 0 0;
    1 0 0 0 0 0;
    0 1 0 0 1 0;
    0 1 0 0 0 0;
    0 0 1 0 0 1;
    0 0 1 0 0 0;
    1 0 0 1 0 0;
    0 1 0 0 1 0;
    0 0 1 0 0 1;
    0 0 0 0 0 0;
])
const _AC  = get_allele_counts(_HAP)
const _POS = Int32[100, 200, 300, 400, 500, 600]

# Python-reference values (computed in neutrality.py, same input)
const REF = (
    tajima_d  =  0.6744138703473721,
    achaz_y   = -0.08490243879044822,
    achaz_y_s = -0.13383771507679418,
    fuli_d    =  1.4377865591209793,
    fuli_d_s  =  1.346144997902163,
    fuli_f    =  1.4787869154243527,
    fuli_f_s  =  1.0836546504342366,
    zeng_e    = -0.5978720490526316,
    fay_wu_h  =  1.6,
    h_norm    =  2.196253177292113,  # standalone fay_wu_h_norm
)

@testset "get_allele_counts" begin
    @test size(_AC) == (2, 6)
    @test all(_AC[1, :] .+ _AC[2, :] .== 10)
    @test _AC[2, :] == Int32[3, 3, 3, 2, 2, 2]
end

@testset "tajima_d" begin
    @test tajima_d(_AC) ≈ REF.tajima_d  atol=1e-12
    @test isnan(tajima_d(_AC, 10))   # S=6 < min_sites=10
end

@testset "achaz_y" begin
    @test achaz_y(_AC) ≈ REF.achaz_y  atol=1e-12
    # n < 3 → NaN
    @test isnan(achaz_y(Matrix{Int32}([1 1; 1 1])))
    # all singletons → S=0 after excluding ξ₁ → NaN
    @test isnan(achaz_y(Matrix{Int32}([9 9 9; 1 1 1])))
end

@testset "achaz_y_star" begin
    @test achaz_y_star(_AC) ≈ REF.achaz_y_s  atol=1e-12
end

@testset "achaz_t" begin
    val = achaz_t(_AC)
    @test isfinite(val)
    # Check it changes with different decay
    val2 = achaz_t(_AC, 0.5)
    @test isfinite(val2)
    @test val != val2
end

@testset "fay_wu_h_norm" begin
    th, h, hn = fay_wu_h_norm(_AC, _POS)
    @test h  ≈ REF.fay_wu_h  atol=1e-12
    @test hn ≈ REF.h_norm    atol=1e-11
    @test isfinite(th)
    # Without positions: theta_h not scaled
    th2, h2, _ = fay_wu_h_norm(_AC)
    @test h2 ≈ h  atol=1e-14
    @test th2 > th  # unscaled > scaled
end

@testset "zeng_e" begin
    @test zeng_e(_AC) ≈ REF.zeng_e  atol=1e-12
end

@testset "fuli_d" begin
    @test fuli_d(_AC) ≈ REF.fuli_d  atol=1e-12
end

@testset "fuli_d_star" begin
    @test fuli_d_star(_AC) ≈ REF.fuli_d_s  atol=1e-12
end

@testset "fuli_f" begin
    @test fuli_f(_AC) ≈ REF.fuli_f  atol=1e-12
end

@testset "fuli_f_star" begin
    @test fuli_f_star(_AC) ≈ REF.fuli_f_s  atol=1e-12
end

@testset "neutrality_stats" begin
    s = neutrality_stats(_AC, _POS)
    @test s.tajima_d ≈ REF.tajima_d  atol=1e-12
    @test s.fay_wu_h ≈ REF.fay_wu_h  atol=1e-12
    @test s.zeng_e   ≈ REF.zeng_e    atol=1e-12
    @test isfinite(s.pi)
    @test isfinite(s.theta_w)
    @test s.pi > 0
    @test s.pi_per_base ≈ s.pi / 501  atol=1e-14
    # theta_l and per-base variants
    tl, tlpb = theta_l(_AC, _POS)
    @test s.theta_l          ≈ tl    atol=1e-14
    @test s.theta_l_per_base ≈ tlpb  atol=1e-14
    @test s.theta_h_per_base ≈ s.theta_h / 501  atol=1e-14
    # Fewer than 3 sites → all NaN
    ac2 = _AC[:, 1:2]
    s2 = neutrality_stats(ac2, _POS[1:2])
    @test isnan(s2.tajima_d)
    @test isnan(s2.theta_l)
end

@testset "theta_watterson" begin
    tw, twpb = theta_watterson(_AC, _POS)
    @test tw   ≈ neutrality_stats(_AC, _POS).theta_w  atol=1e-14
    @test twpb ≈ neutrality_stats(_AC, _POS).theta_w_per_base  atol=1e-14
    _, nanpb = theta_watterson(_AC, _POS[1:1])  # single position
    @test isnan(nanpb)
end

@testset "theta_l" begin
    tl, tlpb = theta_l(_AC, _POS)
    @test tl   > 0
    @test tlpb ≈ tl / 501  atol=1e-14
    _, nanpb = theta_l(_AC, _POS[1:1])  # single position
    @test isnan(nanpb)
    # cross-check against zeng_e internals: theta_l = sum(derived) / (n-1)
    expected_tl = sum(_AC[2, :]) / 9.0
    @test tl ≈ expected_tl  atol=1e-14
end

@testset "theta_pi" begin
    pi_sites = theta_pi(_AC)
    @test length(pi_sites) == 6
    @test sum(pi_sites) ≈ neutrality_stats(_AC, _POS).pi  atol=1e-14
end

@testset "sfs" begin
    s = sfs(_AC)
    @test length(s) == 11   # n+1 = 10+1
    @test s[1] == 0         # no sites with 0 derived
    @test s[4] == 3         # 3 sites with derived count = 3
    @test s[3] == 3         # 3 sites with derived count = 2
    @test sum(s) == 6       # total sites
end

# _HAP has 10 haplotypes, 6 sites.
# Distinct haplotypes (row patterns):
#   [1,0,0,1,0,0] × 2, [1,0,0,0,0,0] × 1, [0,1,0,0,1,0] × 2,
#   [0,1,0,0,0,0] × 1, [0,0,1,0,0,1] × 2, [0,0,1,0,0,0] × 1, [0,0,0,0,0,0] × 1
# K = 7, F = (4+1+4+1+4+1+1)/100 = 0.16

@testset "ewens_watterson" begin
    F, K = ewens_watterson(_HAP)
    @test K == 7
    @test F ≈ 0.16  atol=1e-15
    # n=0 edge case
    @test isnan(ewens_watterson(falses(0, 6)).F)
    @test ewens_watterson(falses(0, 6)).K == 0
end

@testset "zeng_dh" begin
    dh = zeng_dh(_AC)
    @test dh.tajima_d ≈ REF.tajima_d  atol=1e-12
    @test dh.h_norm   ≈ REF.h_norm    atol=1e-11
    # fewer than min_sites → both NaN
    @test isnan(zeng_dh(_AC, 10).tajima_d)
    @test isnan(zeng_dh(_AC, 10).h_norm)
end

@testset "zeng_hew" begin
    hw = zeng_hew(_HAP, _AC)
    @test hw.h_norm ≈ REF.h_norm  atol=1e-11
    @test hw.ew_F   ≈ 0.16        atol=1e-15
    @test hw.ew_K   == 7
end

@testset "zeng_dhew" begin
    dhew = zeng_dhew(_HAP, _AC)
    @test dhew.tajima_d ≈ REF.tajima_d  atol=1e-12
    @test dhew.h_norm   ≈ REF.h_norm    atol=1e-11
    @test dhew.ew_F     ≈ 0.16          atol=1e-15
    @test dhew.ew_K     == 7
    # fewer than min_sites → SFS stats NaN, EW still valid
    dhew2 = zeng_dhew(_HAP, _AC, 10)
    @test isnan(dhew2.tajima_d)
    @test isnan(dhew2.h_norm)
    @test dhew2.ew_F ≈ 0.16  atol=1e-15
    @test dhew2.ew_K == 7
end
