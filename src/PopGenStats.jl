module PopGenStats

using GZip
using htslib_jll: libhts

include("vcf.jl")
include("io.jl")
include("utils.jl")
include("selection_scan.jl")
include("linkage_disequilibrium.jl")
include("neutrality.jl")
include("frequency_sweep_stats.jl")

export read_vcf, vcf_to_hapmap, ihs, nsl, isafe, PartitionAlg, BitmaskAlg, SparseAlg, HybridAlg, WordPackAlg,
       ihs_local, iHSLAlg, iHSLSlideAlg,
       omega, omega_scan, r2_matrix,
       get_allele_counts, sfs, cumulative_sfs, cumulative_vector!,
       theta_watterson, theta_pi, theta_l,
       tajima_d, achaz_y, achaz_y_star, achaz_t,
       fay_wu_h_norm, zeng_e,
       fuli_d, fuli_d_star, fuli_f, fuli_f_star,
       neutrality_stats,
       ewens_watterson, zeng_dh, zeng_hew, zeng_dhew,
       fast_sq_freq_pairs, run_fs_stats, windowed_scan

end # module PopGenStats
