# Manual comparison: Julia run_fs_stats vs Python flexsweep.fv.run_fs_stats
#
# Usage (from repo root):
#   julia --project=. test/test_fs_stats_manual.jl
#
# Structure:
#   - Five region sizes (1–5 Mb): Julia vs Python, per-stat |Δ| reported
#   - Full chromosome: Julia timing only (Python comparison would be redundant)

using Printf, Statistics, PopGenStats, PythonCall, DataFrames

# ── load data ────────────────────────────────────────────────────────────────

@time hap, pos, cm = read_vcf("data/yri_chr1_polarized_giab.vcf.gz")
ac = get_allele_counts(hap)

fs = pyimport("flexsweep")
np = pyimport("numpy")

# ── helpers ──────────────────────────────────────────────────────────────────

function region_snps(pos, n_bp)
    searchsortedlast(pos, pos[1] + n_bp)
end

# Convert a polars DataFrame column to Vector{Float64}, handling null→NaN.
# Polars fill_nan(None) converts IEEE NaN to null; to_numpy() maps null back
# to NaN for Float64 columns.
_to_f64(py_col) = pyconvert(Vector{Float64}, py_col.to_numpy())
_to_i64(py_col) = pyconvert(Vector{Int64},   py_col.to_numpy())

# Convert a single-stat polars DataFrame to a Julia DataFrame.
# The stat column is named Symbol(stat_col) so compare_stat can use the same
# symbol for both the Julia and Python DataFrames.
function py_df_to_jl(py_df, stat_col::String)
    DataFrame(
        :positions        => _to_i64(py_df["positions"]),
        :daf              => _to_f64(py_df["daf"]),
        Symbol(stat_col)  => _to_f64(py_df[stat_col]),
    )
end

# Compare column `stat` (same name in both DataFrames) on common positions.
# Reports: focal counts, position-set discrepancies, max/mean |Δ| on non-NaN
# common values, and NaN agreement between implementations.
function compare_stat(jl_df::DataFrame, py_df::DataFrame, stat::Symbol, label::String)
    pos_jl  = Set(jl_df.positions)
    pos_py  = Set(py_df.positions)
    only_jl = length(setdiff(pos_jl, pos_py))
    only_py = length(setdiff(pos_py, pos_jl))
    common  = intersect(pos_jl, pos_py)

    if isempty(common)
        @printf("  %-12s  n_jl=%5d  n_py=%5d  +jl=%4d  +py=%4d  no common SNPs\n",
                label, nrow(jl_df), nrow(py_df), only_jl, only_py)
        return
    end

    jl_c = sort(filter(r -> r.positions ∈ common, jl_df), :positions)
    py_c = sort(filter(r -> r.positions ∈ common, py_df), :positions)

    jl_v = jl_c[:, stat]
    py_v = py_c[:, stat]   # same column name in both DataFrames

    mask       = .!isnan.(jl_v) .& .!isnan.(py_v)
    diffs      = abs.(jl_v[mask] .- py_v[mask])
    n_nan_both = count(isnan.(jl_v) .& isnan.(py_v))
    n_nan_diff = count(isnan.(jl_v) .⊻ isnan.(py_v))

    max_d  = isempty(diffs) ? NaN : maximum(diffs)
    mean_d = isempty(diffs) ? NaN : mean(diffs)

    @printf("  %-12s  n_jl=%5d  n_py=%5d  +jl=%4d  +py=%4d  max|Δ|=%.3e  mean|Δ|=%.3e  NaN_agree=%d  NaN_diff=%d\n",
            label, nrow(jl_df), nrow(py_df), only_jl, only_py,
            max_d, mean_d, n_nan_both, n_nan_diff)
end

# Build Python inputs from a Julia region slice.
# rec_map: 4-column array [chr=1, ordinal_id, physical_pos, cm=physical_pos]
# The Python fast_sq_freq_pairs reads rec_map[:, -2] = col 2 (0-indexed) as
# the window coordinate, which equals the physical position column.
function make_py_inputs(h1, a1, p1)
    n   = length(p1)
    h2  = np.asarray(permutedims(Matrix{Int8}(h1)))      # (n_snps × n_hap)
    rm  = np.column_stack((
        np.ones(n),          # chromosome (placeholder)
        np.arange(n),        # ordinal id
        np.asarray(p1),      # physical position  ← rec_map[:, -2]
        np.asarray(p1),      # cM (unused by default)
    ))
    _a  = np.asarray(permutedims(Matrix{Int32}(a1)))      # (n_snps × 2)
    return h2, rm, _a
end

# ── 1–5 Mb comparison ────────────────────────────────────────────────────────

println("="^80)
println("run_fs_stats  Julia vs Python  (YRI chr1, 5 region sizes)")
println("="^80)

summary_rows = []

for n_mb in [1, 2, 3, 4, 5]
    idx = region_snps(pos, n_mb * 1_000_000)
    h1  = hap[:, 1:idx]
    a1  = ac[:,  1:idx]
    p1  = pos[1:idx]

    # Julia
    jl_dind, jl_sr, jl_ho, jl_hs = run_fs_stats(h1, a1, p1)

    # Python
    h2, rm, _a = make_py_inputs(h1, a1, p1)
    py_dind_hl, py_sr, py_ho, py_hs = fs.fv.run_fs_stats(h2, _a, rm)

    # Materialise Python polars DataFrames into Julia DataFrames.
    # dind/high_freq/low_freq all live in the same Python DataFrame.
    py_dind_jl = DataFrame(
        positions = _to_i64(py_dind_hl["positions"]),
        daf       = _to_f64(py_dind_hl["daf"]),
        dind      = _to_f64(py_dind_hl["dind"]),
        high_freq = _to_f64(py_dind_hl["high_freq"]),
        low_freq  = _to_f64(py_dind_hl["low_freq"]),
    )

    @printf("\n--- Region ~%d MB  (SNPs 1:%d, span %.2f Mb) ---\n",
            n_mb, idx, (p1[end] - p1[1]) / 1e6)

    # compare_stat requires the stat column to have the same Symbol name in
    # both the Julia and Python DataFrames.
    compare_stat(jl_dind, py_dind_jl,                          :dind,     "dind")
    compare_stat(jl_dind, py_dind_jl,                          :high_freq, "high_freq")
    compare_stat(jl_dind, py_dind_jl,                          :low_freq,  "low_freq")
    compare_stat(jl_sr,   py_df_to_jl(py_sr,  "s_ratio"),  :s_ratio,  "s_ratio")
    compare_stat(jl_ho,   py_df_to_jl(py_ho,  "hapdaf_o"), :hapdaf_o, "hapdaf_o")
    compare_stat(jl_hs,   py_df_to_jl(py_hs,  "hapdaf_s"), :hapdaf_s, "hapdaf_s")

    push!(summary_rows, (mb=n_mb, n_jl=nrow(jl_dind), n_py=nrow(py_dind_jl)))
end

# ── summary table ─────────────────────────────────────────────────────────────

println("\n", "="^80)
println("Summary (focal-SNP counts per region)")
println("="^80)
@printf("%-8s  %-10s  %-10s\n", "Region", "#Julia", "#Python")
for r in summary_rows
    @printf("~%-7s  %-10d  %-10d\n", "$(r.mb)MB", r.n_jl, r.n_py)
end

# ── full chromosome timing ────────────────────────────────────────────────────
# Run on the entire VCF (typical per-chromosome use case).  No Python
# comparison here — the 1–5 Mb results above already validate correctness.

println("\n", "="^80)
println("Full chromosome — Julia timing only")
println("="^80)
@printf("  %d haplotypes × %d SNPs\n", size(hap, 1), size(hap, 2))

t0 = time()
df_dind, df_sr, df_ho, df_hs = run_fs_stats(hap, ac, pos)
t1 = time()

@printf("  elapsed: %.2f s\n", t1 - t0)
@printf("  focal SNPs: %d\n", nrow(df_dind))
if nrow(df_dind) > 0
    @printf("  dind     — min=%.4f  max=%.4f  NaN=%d\n",
            minimum(skipmissing(replace(df_dind.dind,     NaN=>missing))),
            maximum(skipmissing(replace(df_dind.dind,     NaN=>missing))),
            count(isnan, df_dind.dind))
    @printf("  s_ratio  — min=%.4f  max=%.4f  NaN=%d\n",
            minimum(skipmissing(replace(df_sr.s_ratio,   NaN=>missing))),
            maximum(skipmissing(replace(df_sr.s_ratio,   NaN=>missing))),
            count(isnan, df_sr.s_ratio))
    @printf("  hapdaf_o — min=%.4f  max=%.4f  NaN=%d\n",
            minimum(skipmissing(replace(df_ho.hapdaf_o,  NaN=>missing))),
            maximum(skipmissing(replace(df_ho.hapdaf_o,  NaN=>missing))),
            count(isnan, df_ho.hapdaf_o))
    @printf("  hapdaf_s — min=%.4f  max=%.4f  NaN=%d\n",
            minimum(skipmissing(replace(df_hs.hapdaf_s,  NaN=>missing))),
            maximum(skipmissing(replace(df_hs.hapdaf_s,  NaN=>missing))),
            count(isnan, df_hs.hapdaf_s))
end

println("""

Notes on expected differences:
  dind / high_freq / low_freq — small floating-point differences (≤ 1e-12)
      expected from accumulation order; larger diffs indicate a mask mismatch.
  s_ratio  — pure integer counts; should be 0 on common positions.
  hapdaf_o/s — ≤ 1 SNP mismatch at exact-boundary frequencies.
  +jl / +py > 0 — window boundary or focal-frequency filter divergence.
""")
