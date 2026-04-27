# Tests for vcf_to_hapmap
#
# Three genetic-position modes tested:
#   1. CM= tag in VCF INFO
#   2. Decode-like recombination rate map
#   3. No map — physical position as fallback

using Test
using PopGenStats
using PopGenStats: _load_recmap, _lookup_cm!

# ---------------------------------------------------------------------------
# Tiny synthetic VCF written to a tempfile
# ---------------------------------------------------------------------------

const TINY_VCF = """##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description="Phased genotypes">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE1\tSAMPLE2
chr1\t100\trs1\tA\tT\t.\t.\tCM=0.5\tGT\t0|1\t1|0
chr1\t200\trs2\tG\tC\t.\t.\tCM=1.0\tGT\t0|0\t1|1
chr1\t300\t.\tC\tA\t.\t.\tCM=1.5\tGT\t1|1\t0|0
"""

# Decode-like rate map: Chr Begin End cMperMb cM
# interval [0, 200):   1 cM/Mb,  cumulative cM at 0 = 0.0
# interval [200, 400): 2 cM/Mb,  cumulative cM at 200 = 0.0002 (= 0 + 1*200/1e6)
const TINY_RECMAP = """Chr\tBegin\tEnd\tcMperMb\tcM
chr1\t0\t200\t1.0\t0.0
chr1\t200\t400\t2.0\t0.0002
"""

function write_tmpfile(content::String, suffix::String = ".txt")
    f = tempname() * suffix
    write(f, content)
    return f
end

# ---------------------------------------------------------------------------
# Helper: parse .hap and .map outputs
# ---------------------------------------------------------------------------

function read_hap(path)
    lines = readlines(path)
    [split(l) for l in lines if !isempty(l)]
end

function read_map(path)
    lines = readlines(path)
    [split(l) for l in lines if !isempty(l)]
end

# ---------------------------------------------------------------------------
# Mode 1: CM from VCF INFO tag
# ---------------------------------------------------------------------------

@testset "vcf_to_hapmap — CM from VCF" begin
    vcf_path = write_tmpfile(TINY_VCF, ".vcf")
    hap_path = tempname() * ".hap"
    map_path = tempname() * ".map"

    vcf_to_hapmap(vcf_path, hap_path, map_path)

    hap = read_hap(hap_path)
    map = read_map(map_path)

    @test length(hap) == 3              # 3 variants
    @test length(hap[1]) == 4           # 4 haplotypes (2 diploid samples)
    @test hap[1] == ["0", "1", "1", "0"]  # SAMPLE1=0|1, SAMPLE2=1|0
    @test hap[2] == ["0", "0", "1", "1"]
    @test hap[3] == ["1", "1", "0", "0"]

    @test length(map) == 3
    @test map[1][1] == "chr1"
    @test map[1][2] == "rs1"
    @test parse(Float64, map[1][3]) ≈ 0.5
    @test parse(Int, map[1][4]) == 100

    # SNP with no ID gets chr:pos fallback
    @test map[3][2] == "chr1:300"
    @test parse(Float64, map[3][3]) ≈ 1.5

    rm.([vcf_path, hap_path, map_path])
end

# ---------------------------------------------------------------------------
# Mode 2: Decode-like recombination map
# ---------------------------------------------------------------------------

@testset "vcf_to_hapmap — decode recmap interpolation" begin
    vcf_path    = write_tmpfile(TINY_VCF, ".vcf")
    recmap_path = write_tmpfile(TINY_RECMAP, ".txt")
    hap_path    = tempname() * ".hap"
    map_path    = tempname() * ".map"

    vcf_to_hapmap(vcf_path, hap_path, map_path; recmap = recmap_path)

    map = read_map(map_path)
    @test length(map) == 3

    # pos=100, interval [0,200): cm = 0.0 + 1.0 * (100-0)/1e6 = 1e-4
    @test parse(Float64, map[1][3]) ≈ 1e-4 atol=1e-10

    # pos=200, interval [200,400): cm = 0.0002 + 2.0 * (200-200)/1e6 = 0.0002
    @test parse(Float64, map[2][3]) ≈ 0.0002 atol=1e-10

    # pos=300, interval [200,400): cm = 0.0002 + 2.0 * (300-200)/1e6 = 0.0004
    @test parse(Float64, map[3][3]) ≈ 0.0004 atol=1e-10

    # Hap content unchanged (recmap only affects map, not hap)
    hap = read_hap(hap_path)
    @test hap[1] == ["0", "1", "1", "0"]

    rm.([vcf_path, recmap_path, hap_path, map_path])
end

# ---------------------------------------------------------------------------
# Mode 3: No genetic map — physical position as fallback
# ---------------------------------------------------------------------------

@testset "vcf_to_hapmap — no genetic map fallback" begin
    # VCF with no CM= in INFO
    vcf_no_cm = replace(TINY_VCF, r"CM=[0-9.]+;" => "")
    vcf_no_cm = replace(vcf_no_cm, r"CM=[0-9.]+" => ".")
    vcf_no_cm = replace(vcf_no_cm, "\t.\tGT" => "\t.\tGT")  # INFO stays as "."
    # Rebuild VCF with empty INFO
    vcf_no_cm = """##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description="Phased genotypes">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE1\tSAMPLE2
chr1\t100\trs1\tA\tT\t.\t.\t.\tGT\t0|1\t1|0
chr1\t200\trs2\tG\tC\t.\t.\t.\tGT\t0|0\t1|1
"""
    vcf_path = write_tmpfile(vcf_no_cm, ".vcf")
    hap_path = tempname() * ".hap"
    map_path = tempname() * ".map"

    vcf_to_hapmap(vcf_path, hap_path, map_path)  # no recmap, no CM in VCF

    map = read_map(map_path)
    @test length(map) == 2
    # Genetic position falls back to physical position
    @test parse(Float64, map[1][3]) ≈ 100.0
    @test parse(Float64, map[2][3]) ≈ 200.0

    rm.([vcf_path, hap_path, map_path])
end

# ---------------------------------------------------------------------------
# _RecMapCursor: edge cases
# ---------------------------------------------------------------------------

@testset "_RecMapCursor edge cases" begin
    recmap_path = write_tmpfile(TINY_RECMAP, ".txt")
    cur = _load_recmap(recmap_path)

    # Position within first interval
    @test _lookup_cm!(cur, "chr1", 100) ≈ 1e-4 atol=1e-10

    # Position at start of second interval
    @test _lookup_cm!(cur, "chr1", 200) ≈ 0.0002 atol=1e-10

    # Position beyond last interval (extrapolate forward with last rate)
    @test _lookup_cm!(cur, "chr1", 500) ≈ 0.0002 + 2.0 * (500 - 200) / 1e6 atol=1e-10

    # Position before first interval (clamp to 0)
    cur2 = _load_recmap(recmap_path)
    val = _lookup_cm!(cur2, "chr1", -100)
    @test val ≈ 0.0  # max(0, negative) = 0

    # Unknown chromosome → fallback to physical position
    @test _lookup_cm!(cur, "chrUnknown", 12345) ≈ 12345.0

    rm(recmap_path)
end

# ---------------------------------------------------------------------------
# Smoke test on the real YRI VCF (CM from INFO, first 5k sites)
# ---------------------------------------------------------------------------

@testset "vcf_to_hapmap smoke test (YRI chr22)" begin
    vcf = joinpath(@__DIR__, "..", "data", "yri_chr22_polarized_giab.vcf.gz")
    isfile(vcf) || (println("YRI VCF not found, skipping"); return)

    hap_path = tempname() * ".hap"
    map_path = tempname() * ".map"

    vcf_to_hapmap(vcf, hap_path, map_path)

    hap_lines = countlines(hap_path)
    map_lines = countlines(map_path)
    @test hap_lines == map_lines
    @test hap_lines > 100_000

    # Spot-check first line of .hap: 216 space-separated values
    first_hap = split(readline(hap_path))
    @test length(first_hap) == 216
    @test all(x -> x == "0" || x == "1", first_hap)

    # Spot-check first line of .map: 4 fields, cM > 0
    first_map = split(readline(map_path))
    @test length(first_map) == 4
    @test first_map[1] == "chr22"
    @test parse(Float64, first_map[3]) > 0.0

    rm.([hap_path, map_path])
end
