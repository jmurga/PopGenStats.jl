using Printf, Statistics, PopGenStats, PythonCall, DataFrames

@time hap, pos, cm = read_vcf("data/yri_chr1_polarized_giab.vcf.gz")
fs = pyimport("flexsweep")
np = pyimport("numpy")

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

# Return the index of the last SNP whose position is within n_bp of the first
function region_snps(pos, n_bp)
    searchsortedlast(pos, pos[1] + n_bp)
end

# Convert Python isafe() output to a Julia DataFrame with canonical column names
function py_isafe_to_df(py_df)
    DataFrame(
        positions   = pyconvert(Vector{Int64},   py_df["id"].to_numpy()),
        daf         = pyconvert(Vector{Float64}, py_df["freq"].to_numpy()),
        isafe       = pyconvert(Vector{Float64}, py_df["isafe"].to_numpy()),
        ordinal_pos = pyconvert(Vector{Int64},   py_df["ordinal_pos"].to_numpy()),
        tier        = pyconvert(Vector{Int64},   py_df["tier"].to_numpy()),
    )
end

# ---------------------------------------------------------------------------
# comparison across five region sizes
# ---------------------------------------------------------------------------

println("="^72)
println("iSAFE Julia vs Python comparison (YRI chr1, 5 region sizes)")
println("="^72)

diffs = []  # collect per-region summary for the final list

for n_mb in [1, 2, 3, 4, 5]
    n_bp  = n_mb * 1_000_000
    idx   = region_snps(pos, n_bp)
    h1    = hap[:, 1:idx]
    p     = pos[1:idx]
    h2    = np.asarray(permutedims(Int8.(h1)))
    _p    = np.asarray(p)

    t_jl = isafe(h1, p)
    t_py = py_isafe_to_df(fs.fv.isafe(h2, _p))

    # --- position sets ---
    pos_jl   = Set(Int64.(t_jl.positions))
    pos_py   = Set(Int64.(t_py.positions))
    only_jl  = sort(collect(setdiff(pos_jl, pos_py)))
    only_py  = sort(collect(setdiff(pos_py, pos_jl)))
    common   = intersect(pos_jl, pos_py)

    # --- filter to common positions and sort ---
    jl_c = sort(filter(r -> Int64(r.positions) in common, t_jl), :positions)
    py_c = sort(filter(r -> Int64(r.positions) in common, t_py), :positions)

    # --- score differences on common SNPs ---
    isafe_diffs = abs.(jl_c.isafe .- py_c.isafe)
    max_diff    = isempty(isafe_diffs) ? NaN : maximum(isafe_diffs)
    mean_diff   = isempty(isafe_diffs) ? NaN : mean(isafe_diffs)

    # --- tier agreement on common SNPs ---
    tier_mismatch = count(jl_c.tier .!= py_c.tier)

    # --- ordinal_pos agreement on common SNPs ---
    ordpos_mismatch = count(jl_c.ordinal_pos .!= py_c.ordinal_pos)

    @printf("\n--- Region ~%dMB  (SNPs 1:%d, span %.2f Mb) ---\n",
            n_mb, idx, (p[end] - p[1]) / 1e6)
    @printf("  Candidates — Julia: %4d  |  Python: %4d\n", nrow(t_jl), nrow(t_py))
    @printf("  Only Julia:  %d  |  Only Python: %d  |  Common: %d\n",
            length(only_jl), length(only_py), length(common))
    @printf("  iSAFE Δ on common — max: %.2e  mean: %.2e\n", max_diff, mean_diff)
    @printf("  Tier mismatches: %d  |  ordinal_pos mismatches: %d\n",
            tier_mismatch, ordpos_mismatch)

    if !isempty(only_jl)
        println("  Positions only in Julia (first 5):  ", first(only_jl, 5))
    end
    if !isempty(only_py)
        println("  Positions only in Python (first 5): ", first(only_py, 5))
    end

    # side-by-side for the top-5 by Julia iSAFE score
    if !isempty(jl_c)
        top5 = sort(jl_c, :isafe, rev=true)[1:min(5,nrow(jl_c)), :]
        println("  Top-5 common SNPs by Julia iSAFE score:")
        println("    ", rpad("pos", 12), rpad("tier_jl", 9), rpad("isafe_jl", 14),
                rpad("isafe_py", 14), "Δ")
        for r in eachrow(top5)
            py_row = only(filter(x -> x.positions == r.positions, py_c))
            @printf("    %-12d %-9d %-14.6f %-14.6f %.2e\n",
                    r.positions, r.tier, r.isafe, py_row.isafe,
                    abs(r.isafe - py_row.isafe))
        end
    end

    push!(diffs, (mb=n_mb, n_jl=nrow(t_jl), n_py=nrow(t_py),
                  only_jl=length(only_jl), only_py=length(only_py),
                  max_diff=max_diff, tier_mm=tier_mismatch))
end

# ---------------------------------------------------------------------------
# summary table
# ---------------------------------------------------------------------------
println("\n", "="^72)
println("Summary")
println("="^72)
println(rpad("Region",8), rpad("#Julia",8), rpad("#Python",9),
        rpad("+Julia",8), rpad("+Python",9), rpad("max|Δ|",12), "tier_mm")
for d in diffs
    @printf("%-8s %-8d %-9d %-8d %-9d %-12.2e %d\n",
            "~$(d.mb)MB", d.n_jl, d.n_py, d.only_jl, d.only_py,
            d.max_diff, d.tier_mm)
end

# ---------------------------------------------------------------------------
# ISSUE LIST — remaining differences to investigate
# ---------------------------------------------------------------------------
println("""

Issues to resolve for exact agreement with Python:

1. CANDIDATE POSITIONS
   - If only_jl or only_py > 0: rolling-window boundary or head(k) tie-breaking
     diverges. Julia sortperm! vs Polars stable sort may break float ties
     differently when two SNPs have identical SAFE scores.
     → Fix: verify that Polars and Julia sortperm! produce identical stable-sort
       order. If not, replicate Python's tie-breaking (e.g. prefer lower
       ordinal_pos on ties) explicitly in the Julia sort.

2. iSAFE SCORE VALUES (max|Δ| > 0)
   - Possible sources of numerical difference on common SNPs:
     a) HAF computation: Python uses (hap.T @ hap).sum(1) (Gram matrix) vs
        Julia's BLAS gemv hap_f*cnt. Both are mathematically identical for
        0/1 matrices; should be exact in float64 unless n_hap*n_win overflows
        mantissa (unlikely for typical region sizes).
     b) Ψ-matrix kappa: Python's np.unique vs Julia's sort+count-unique.
        For float64 HAF values, both rely on exact equality — identical if
        HAF values are identical (see (a)).
     c) alpha normalisation: sum(Psi1) ordering. Both use pairwise summation
        (Julia sum() is pairwise by default); differences possible at ~1e-15.
     d) dot product Ψ·α: Julia explicit loop vs Python np.dot. Same order
        of operations expected; sub-ULP differences possible.

3. TIER ASSIGNMENT
   - Tier mismatches on common positions indicate a SNP was placed in tier 1
     by one impl and tier 2 by the other. Root cause: a SNP is both a top-1
     per some window (tier 1) AND in top-15 of another (tier 2). Python's
     `setdiff` on ordinal arrays vs Julia's setdiff on Sets should agree,
     but verify the ordinal_pos values are identical first.

4. ORDINAL_POS MISMATCHES
   - If ordinal_pos_mismatch > 0 for common positions: the 0-based indexing
     convention differs. Julia uses (1-based ord - 1); Python uses 0-based
     np.arange(w_start, w_end) ordinals. Verify both index into the same
     filtered (polymorphic) array of the same length.
""")
