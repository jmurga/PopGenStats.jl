# VCF reading and conversion utilities.
# Using htslib_jll to easily call htslib functions

# ##############################################################################
# Chunk-based streaming reader — avoids per-line String allocation.
# ##############################################################################

const _CHUNK_SIZE = 1 << 16   # 64 KB

mutable struct _LineReader
    io       :: IO
    chunk    :: Vector{UInt8}
    chunk_n  :: Int
    chunk_i  :: Int
    line_buf :: Vector{UInt8}
    line_n   :: Int
    eof      :: Bool
end

_LineReader(io::IO) = _LineReader(
    io, Vector{UInt8}(undef, _CHUNK_SIZE), 0, 1,
    Vector{UInt8}(undef, 8192), 0, false,
)

function _readline!(r::_LineReader)::Bool
    r.eof && return false
    r.line_n = 0
    while true
        if r.chunk_i > r.chunk_n
            n = readbytes!(r.io, r.chunk, length(r.chunk))
            r.chunk_n = n
            r.chunk_i = 1
            if n == 0
                r.eof = true
                return r.line_n > 0
            end
        end
        b = @inbounds r.chunk[r.chunk_i]
        r.chunk_i += 1
        if b == 0x0a                           # '\n'
            if r.line_n > 0 && @inbounds(r.line_buf[r.line_n]) == 0x0d   # '\r'
                r.line_n -= 1
            end
            return true
        end
        r.line_n += 1
        if r.line_n > length(r.line_buf)
            resize!(r.line_buf, 2 * length(r.line_buf))
        end
        @inbounds r.line_buf[r.line_n] = b
    end
end

# ##############################################################################
# Zero-allocation parsers
# ##############################################################################

function _count_byte(buf::Vector{UInt8}, n::Int, b::UInt8)::Int
    c = 0
    @inbounds for i in 1:n
        buf[i] == b && (c += 1)
    end
    return c
end

function _find_tabs_bytes!(tab::Vector{Int}, buf::Vector{UInt8}, n::Int)::Bool
    tc = 0
    @inbounds for i in 1:n
        if buf[i] == 0x09                      # '\t'
            tc += 1; tab[tc] = i
            tc == 9 && return true
        end
    end
    return false
end

# Integer from buf[lo:hi] (1-indexed, ASCII digits only, no sign)
function _parse_int_bytes(buf::Vector{UInt8}, lo::Int, hi::Int)::Int
    v = 0
    @inbounds for i in lo:hi
        v = 10v + (buf[i] - 0x30)
    end
    return v
end

# Plain decimal float — no sign, no scientific notation (sufficient for cM/bp)
function _parse_float_bytes(buf::Vector{UInt8}, lo::Int, hi::Int)::Float64
    dot = 0
    @inbounds for i in lo:hi
        buf[i] == 0x2e && (dot = i; break)   # '.'
    end
    dot == 0 && return Float64(_parse_int_bytes(buf, lo, hi))
    int_part = dot > lo ? _parse_int_bytes(buf, lo, dot - 1) : 0
    frac_int = _parse_int_bytes(buf, dot + 1, hi)
    return Float64(int_part) + frac_int / 10.0^(hi - dot)
end

function _parse_cm_bytes(buf::Vector{UInt8}, lo::Int, hi::Int)::Float64
    i = lo
    @inbounds while i <= hi - 2
        if buf[i] == 0x43 && buf[i+1] == 0x4d && buf[i+2] == 0x3d   # 'C','M','='
            val_start = i + 3
            val_end   = val_start
            while val_end <= hi && buf[val_end] != 0x3b               # ';'
                val_end += 1
            end
            return _parse_float_bytes(buf, val_start, val_end - 1)
        end
        i += 1
    end
    return NaN
end

# ##############################################################################
# read_vcf dispatch types
# ##############################################################################

"""Default `read_vcf` backend: one bit-write per haplotype per site."""
struct DefaultReadAlg end

"""
Word-packing `read_vcf` backend.

Packs 64 GT `Int32` values → one `UInt64` word and writes directly to
`BitMatrix.chunks`, reducing inner-loop stores from `n_hap` to `⌈n_hap/64⌉`.
~10–60× faster for large cohorts (n_hap ≥ 500).
"""
struct WordPackAlg end

# ##############################################################################
# WordPackAlg helpers
# ##############################################################################

"""
Pack up to 64 GT Int32 values from `ptr[lo:hi]` into a single UInt64.
Bit b (0-based) is set iff `(ptr[lo+b] >> 1) == 2` (ALT allele).
"""
@inline function _pack_gt_word(ptr::Ptr{Int32}, lo::Int, hi::Int)::UInt64
    word = UInt64(0)
    @inbounds for i in lo:hi
        (unsafe_load(ptr, i) >> 1 == Int32(2)) && (word |= UInt64(1) << (i - lo))
    end
    word
end

"""
Pack all `n_hap` GT Int32 values from `ptr` into `buf` (length `n_words = ⌈n_hap/64⌉`).
"""
function _pack_gt_col!(buf::Vector{UInt64}, ptr::Ptr{Int32}, n_hap::Int, n_words::Int)
    @inbounds for w in 1:n_words
        lo = (w - 1) * 64 + 1
        hi = min(w * 64, n_hap)
        buf[w] = _pack_gt_word(ptr, lo, hi)
    end
end

"""
Write `n_words` packed UInt64 words in `buf` into column `j` of `haps.chunks`.
Handles non-word-aligned column starts (same shift arithmetic as `_extract_col_bm!`
in SelectionScans.jl, but in the write direction using OR).
"""
function _write_col_bm!(haps::BitMatrix, buf::Vector{UInt64}, j::Int, n_hap::Int, n_words::Int)
    chunks = haps.chunks
    bit0   = (j - 1) * n_hap       # 0-based start bit of column j in chunks
    w0     = bit0 >> 6              # 0-based index of the first target chunk
    shift  = bit0 & 63
    if shift == 0
        @inbounds for w in 1:n_words
            chunks[w0 + w] = buf[w]
        end
    else
        rshift = 64 - shift
        @inbounds for w in 1:n_words
            chunks[w0 + w] |= buf[w] << shift
            hi_idx = w0 + w + 1
            hi_idx <= length(chunks) && (chunks[hi_idx] |= buf[w] >> rshift)
        end
    end
end

# ##############################################################################
# read_vcf  — htslib two-pass implementation
#
#   Pass 1 — stream with bcf_read; count sites that carry a "CM" INFO tag.
#             n_samples is taken from the first record (_n_sample).
#   Pre-allocate BitMatrix(n_haps, n_sites) + pos/cm vectors exactly.
#   Pass 2 — fill in-place.
#
# Key allocation property of bcf_get_*_values:
#   htslib reallocs the *dst C buffer on the first call, then reuses it for
#   every subsequent call of the same size.  By NOT freeing between sites
#   we pay one malloc per buffer type (two total) across the entire file.
# ##############################################################################

"""
    read_vcf(filename) -> (haps, pos, cm)

Read a phased, biallelic VCF (plain or `.gz`) into a `BitMatrix`.

Returns:
- `haps::BitMatrix` — shape `(n_haps, n_sites)`, rows = haplotypes, cols = sites;
  `true` = derived allele (ALT)
- `pos::Vector{Int32}` — physical positions (bp, 1-based)
- `cm::Vector{Float64}` — genetic positions (cM) from the `CM=` INFO tag, or
  physical positions in bp when no `CM=` tag is present in the file (e.g. msms output).
  Sites with a missing CM tag are silently dropped only when other sites carry one.
"""
function read_vcf(filename::AbstractString)::Tuple{BitMatrix,Vector{Int32},Vector{Float64}}
    filename_c = String(filename)

    # ----- Pass 1: count n_samples, n_sites_cm, and n_sites_total -----
    fp  = _hts_open(filename_c, "r")
    fp == C_NULL && error("read_vcf: cannot open $filename")
    _hts_set_threads(fp, Threads.nthreads())
    hdr = _bcf_hdr_read(fp)
    hdr == C_NULL && (_hts_close(fp); error("read_vcf: cannot read header of $filename"))
    rec = _bcf_init()

    n_samples  = 0
    n_sites_cm = 0   # sites carrying a CM= INFO tag
    n_total    = 0   # all records
    dst_cm     = Ref(Ptr{Cvoid}(C_NULL))
    ndst_cm    = Ref(Cint(0))

    while _bcf_read(fp, hdr, rec) >= 0
        n_samples == 0 && (n_samples = Int(_n_sample(rec)))
        n_total += 1
        _bcf_unpack(rec, BCF_UN_INFO)
        _bcf_get_info_values(hdr, rec, "CM", dst_cm, ndst_cm, BCF_HT_REAL) > 0 && (n_sites_cm += 1)
    end
    dst_cm[] != C_NULL && (Libc.free(dst_cm[]); dst_cm[] = C_NULL; ndst_cm[] = Cint(0))

    _bcf_destroy(rec)
    _bcf_hdr_destroy(hdr)
    _hts_close(fp)

    n_samples == 0 && return BitMatrix(undef, 0, 0), Int32[], Float64[]

    # If the file has no CM tags at all, fall back to using all sites with pos as cm.
    has_cm  = n_sites_cm > 0
    n_sites = has_cm ? n_sites_cm : n_total
    n_sites == 0 && return falses(2 * n_samples, 0), Int32[], Float64[]

    # ----- Pre-allocate output arrays -----
    n_haps = 2 * n_samples
    haps   = falses(n_haps, n_sites)
    pos    = Vector{Int32}(undef, n_sites)
    cm     = Vector{Float64}(undef, n_sites)

    # ----- Pass 2: fill in-place -----
    fp2  = _hts_open(filename_c, "r")
    _hts_set_threads(fp2, Threads.nthreads())
    hdr2 = _bcf_hdr_read(fp2)
    rec2 = _bcf_init()

    dst_cm2  = Ref(Ptr{Cvoid}(C_NULL))
    ndst_cm2 = Ref(Cint(0))
    dst_gt   = Ref(Ptr{Cvoid}(C_NULL))
    ndst_gt  = Ref(Cint(0))

    j = 0
    while _bcf_read(fp2, hdr2, rec2) >= 0
        _bcf_unpack(rec2, BCF_UN_INFO)
        cm_found = _bcf_get_info_values(hdr2, rec2, "CM", dst_cm2, ndst_cm2, BCF_HT_REAL) > 0
        # When file has CM tags: skip sites missing one; when no tags: include all.
        has_cm && !cm_found && continue

        _bcf_unpack(rec2, BCF_UN_FMT)
        _bcf_get_format_values(hdr2, rec2, "GT", dst_gt, ndst_gt, BCF_HT_INT) > 0 || continue

        j += 1
        pos[j] = Int32(_pos(rec2) + 1)       # htslib is 0-based → 1-based Int32
        cm[j]  = has_cm ? Float64(unsafe_load(Ptr{Float32}(dst_cm2[]), 1)) : Float64(pos[j])

        ptr = Ptr{Int32}(dst_gt[])
        @inbounds for i in 1:n_haps
            # htslib GT encoding: val = (allele+1)<<1 | phased
            # ALT allele (1) → val>>1 == 2
            haps[i, j] = (unsafe_load(ptr, i) >> 1) == Int32(2)
        end
    end

    dst_cm2[] != C_NULL && Libc.free(dst_cm2[])
    dst_gt[]  != C_NULL && Libc.free(dst_gt[])
    _bcf_destroy(rec2)
    _bcf_hdr_destroy(hdr2)
    _hts_close(fp2)

    # Trim if some records lacked GT (rare but possible).
    j < n_sites && return haps[:, 1:j], pos[1:j], cm[1:j]
    return haps, pos, cm
end

# ##############################################################################
# read_vcf — WordPackAlg dispatch
# ##############################################################################

"""
    read_vcf(filename, WordPackAlg()) -> (haps, pos, cm)

Same as `read_vcf(filename)` but fills the BitMatrix using word-level GT packing:
64 haplotypes are decoded and packed into one UInt64 per inner-loop iteration,
then written directly to `BitMatrix.chunks`.  Reduces inner-loop stores from
`n_hap` to `⌈n_hap/64⌉` — ~10–60× faster for large cohorts (n_hap ≥ 500).
"""
function read_vcf(filename::AbstractString, ::WordPackAlg)::Tuple{BitMatrix,Vector{Int32},Vector{Float64}}
    filename_c = String(filename)

    fp  = _hts_open(filename_c, "r")
    fp == C_NULL && error("read_vcf: cannot open $filename")
    _hts_set_threads(fp, Threads.nthreads())
    hdr = _bcf_hdr_read(fp)
    hdr == C_NULL && (_hts_close(fp); error("read_vcf: cannot read header of $filename"))
    rec = _bcf_init()

    n_samples  = 0
    n_sites_cm = 0
    n_total    = 0
    dst_cm     = Ref(Ptr{Cvoid}(C_NULL))
    ndst_cm    = Ref(Cint(0))

    while _bcf_read(fp, hdr, rec) >= 0
        n_samples == 0 && (n_samples = Int(_n_sample(rec)))
        n_total += 1
        _bcf_unpack(rec, BCF_UN_INFO)
        _bcf_get_info_values(hdr, rec, "CM", dst_cm, ndst_cm, BCF_HT_REAL) > 0 && (n_sites_cm += 1)
    end
    dst_cm[] != C_NULL && (Libc.free(dst_cm[]); dst_cm[] = C_NULL; ndst_cm[] = Cint(0))

    _bcf_destroy(rec)
    _bcf_hdr_destroy(hdr)
    _hts_close(fp)

    n_samples == 0 && return BitMatrix(undef, 0, 0), Int32[], Float64[]

    has_cm  = n_sites_cm > 0
    n_sites = has_cm ? n_sites_cm : n_total
    n_sites == 0 && return falses(2 * n_samples, 0), Int32[], Float64[]

    n_haps  = 2 * n_samples
    n_words = cld(n_haps, 64)
    haps    = falses(n_haps, n_sites)
    pos     = Vector{Int32}(undef, n_sites)
    cm      = Vector{Float64}(undef, n_sites)
    gt_buf  = Vector{UInt64}(undef, n_words)

    fp2  = _hts_open(filename_c, "r")
    _hts_set_threads(fp2, Threads.nthreads())
    hdr2 = _bcf_hdr_read(fp2)
    rec2 = _bcf_init()

    dst_cm2  = Ref(Ptr{Cvoid}(C_NULL))
    ndst_cm2 = Ref(Cint(0))
    dst_gt   = Ref(Ptr{Cvoid}(C_NULL))
    ndst_gt  = Ref(Cint(0))

    j = 0
    while _bcf_read(fp2, hdr2, rec2) >= 0
        _bcf_unpack(rec2, BCF_UN_INFO)
        cm_found = _bcf_get_info_values(hdr2, rec2, "CM", dst_cm2, ndst_cm2, BCF_HT_REAL) > 0
        has_cm && !cm_found && continue

        _bcf_unpack(rec2, BCF_UN_FMT)
        _bcf_get_format_values(hdr2, rec2, "GT", dst_gt, ndst_gt, BCF_HT_INT) > 0 || continue

        j += 1
        pos[j] = Int32(_pos(rec2) + 1)       # htslib is 0-based → 1-based Int32
        cm[j]  = has_cm ? Float64(unsafe_load(Ptr{Float32}(dst_cm2[]), 1)) : Float64(pos[j])

        ptr = Ptr{Int32}(dst_gt[])
        _pack_gt_col!(gt_buf, ptr, n_haps, n_words)
        _write_col_bm!(haps, gt_buf, j, n_haps, n_words)
    end

    dst_cm2[] != C_NULL && Libc.free(dst_cm2[])
    dst_gt[]  != C_NULL && Libc.free(dst_gt[])
    _bcf_destroy(rec2)
    _bcf_hdr_destroy(hdr2)
    _hts_close(fp2)

    j < n_sites && return haps[:, 1:j], pos[1:j], cm[1:j]
    return haps, pos, cm
end


# ##############################################################################
# Allel counting from BitMatrix
# ##############################################################################

"""
    get_allele_counts(hap::BitMatrix) -> Matrix{Int32}

Convert a (n_hap × n_snps) haplotype matrix to a (2 × n_snps) allele-count matrix.
Row 1 = ancestral (0) count, row 2 = derived (1) count.
"""
function get_allele_counts(hap::BitMatrix)
    n_hap, n_snps = size(hap)
    ac = Matrix{Int32}(undef, 2, n_snps)
    @inbounds for j in 1:n_snps
        alt = Int32(count(@view hap[:, j]))
        ac[2, j] = alt
        ac[1, j] = Int32(n_hap) - alt
    end
    return ac
end

function get_allele_counts(hap::AbstractMatrix{Bool})
    n_hap, n_snps = size(hap)
    ac = Matrix{Int32}(undef, 2, n_snps)
    @inbounds for j in 1:n_snps
        alt = Int32(count(@view hap[:, j]))
        ac[2, j] = alt
        ac[1, j] = Int32(n_hap) - alt
    end
    return ac
end

# ##############################################################################
# Shared helpers  (used by vcf_to_hapmap — String-based)
# ##############################################################################

# Scan line[lo:hi] for "CM=" and return its Float64 value, or NaN
function _parse_cm(line::AbstractString, lo::Int, hi::Int)::Float64
    i = lo
    while i <= hi - 2
        if line[i] == 'C' && line[i+1] == 'M' && line[i+2] == '='
            val_start = i + 3
            val_end   = val_start
            while val_end <= hi && line[val_end] != ';'
                val_end += 1
            end
            return parse(Float64, line[val_start:val_end-1])
        end
        i += 1
    end
    return NaN
end

# Scan for the first 9 tab positions in a VCF data line.
@inline function _find_tabs!(tab::Vector{Int}, line::AbstractString)::Bool
    tc = 0
    @inbounds for i in 1:length(line)
        if line[i] == '\t'
            tc += 1; tab[tc] = i
            tc == 9 && return true
        end
    end
    return false
end

# ##############################################################################
# Decode-like recombination rate map  (for vcf_to_hapmap)
# Need to refactor to DataFrames some parts
# ##############################################################################

# One row of the rate map: stores cumulative cM at begin_bp + rate for interpolation
struct _RateInterval
    begin_bp    :: Int
    cm_at_begin :: Float64
    cm_per_mb   :: Float64
end

struct _RecMapChr
    ivs :: Vector{_RateInterval}   # sorted by begin_bp
end

# Streaming cursor — advances forward through intervals as positions increase
mutable struct _RecMapCursor
    by_chr  :: Dict{String, _RecMapChr}
    cur_chr :: String
    cur_idx :: Int
end

"""
    _load_recmap(filename) -> _RecMapCursor

Read a decode-like recombination rate map (plain or `.gz`).

Expected columns (tab or whitespace separated; any header is auto-skipped):
  Chr   Begin   End   cMperMb   cM
where `cM` is the cumulative genetic position at `Begin`.

"""
function _load_recmap(filename::AbstractString)::_RecMapCursor
    opener = endswith(filename, ".gz") ? GZip.open : open

    raw = Dict{String, Vector{Tuple{Int,Float64,Float64}}}()

    opener(filename) do f
        for line in eachline(f)
            (isempty(strip(line)) || startswith(line, '#')) && continue
            fields = split(line)
            length(fields) < 5 && continue

            # Auto-skip header: Begin (field 2) must be a valid integer
            begin_bp = tryparse(Int, fields[2])
            begin_bp === nothing && continue

            chr         = String(fields[1])
            cm_per_mb   = tryparse(Float64, fields[4])
            cm_at_begin = tryparse(Float64, fields[5])
            (cm_per_mb === nothing || cm_at_begin === nothing) && continue

            v = get!(Vector{Tuple{Int,Float64,Float64}}, raw, chr)
            push!(v, (begin_bp, cm_per_mb, cm_at_begin))
        end
    end

    by_chr = Dict{String, _RecMapChr}()
    for (chr, rows) in raw
        sort!(rows, by = r -> r[1])
        ivs = [_RateInterval(r[1], r[3], r[2]) for r in rows]
        by_chr[chr] = _RecMapChr(ivs)
    end
    return _RecMapCursor(by_chr, "", 1)
end

"""
Interpolate the genetic position (cM) at `pos` on `chrom`.

Uses a forward-advancing cursor: valid only for monotonically increasing
positions within a chromosome (i.e., streaming in VCF order).
Falls back to `Float64(pos)` when the chromosome is absent from the map.
"""
function _lookup_cm!(cur::_RecMapCursor, chrom::String, pos::Int)::Float64
    if chrom != cur.cur_chr
        cur.cur_chr = chrom
        cur.cur_idx = 1
    end
    !haskey(cur.by_chr, chrom) && return Float64(pos)

    ivs = cur.by_chr[chrom].ivs
    n   = length(ivs)
    # Advance past all intervals whose next start is ≤ pos
    while cur.cur_idx < n && ivs[cur.cur_idx + 1].begin_bp <= pos
        cur.cur_idx += 1
    end

    iv = ivs[cur.cur_idx]
    # Unified formula: forward interpolation within interval, or
    # backward extrapolation before the first interval (clamped to 0)
    return max(0.0, iv.cm_at_begin + iv.cm_per_mb * (pos - iv.begin_bp) / 1_000_000.0)
end

# ##############################################################################
# vcf_to_hapmap
# ##############################################################################

"""
    vcf_to_hapmap(vcf, hap, map; recmap=nothing)

Convert a phased, biallelic VCF (plain or `.gz`) to hapbin/selscan-compatible
`.hap` and `.map` files.  Streams line-by-line — memory use is O(1) in n_sites.

## Output formats

**`.hap`** — one row per variant, one space-separated column per haplotype (`0`/`1`).

**`.map`** — one row per variant, four tab-separated columns:
```
CHR   SNP_ID   cM   BP
```

## Genetic position (priority order)

| Priority | Source |
|---|---|
| 1 | `recmap` file provided → decode-like rate map interpolation |
| 2 | `CM=` tag present in VCF INFO → use that value |
| 3 | Neither → physical position (BP) written in the cM column |

## `recmap` file format (decode-like)

Whitespace-separated, any header line auto-skipped:
```
Chr   Begin   End   cMperMb   cM
```
where `cM` is the cumulative genetic distance at `Begin`.
"""
function vcf_to_hapmap(
    vcf_file::AbstractString,
    hap_file::AbstractString,
    map_file::AbstractString;
    recmap::Union{Nothing, AbstractString} = nothing,
)::Nothing
    cursor = isnothing(recmap) ? nothing : _load_recmap(recmap)
    opener = endswith(vcf_file, ".gz") ? GZip.open : open
    n_haps = 0
    tab    = zeros(Int, 9)

    open(hap_file, "w") do hf
    open(map_file, "w") do mf
        opener(vcf_file) do vf
            for line in eachline(vf)
                if startswith(line, "##")
                    continue
                elseif startswith(line, "#CHROM")
                    n_haps = 2 * (count('\t', line) - 8)
                    continue
                end
                n_haps == 0 && continue
                _find_tabs!(tab, line) || continue

                chrom   = line[1:tab[1]-1]
                pos_int = parse(Int, line[tab[1]+1:tab[2]-1])

                # Use VCF ID field when available
                raw_id  = line[tab[2]+1:tab[3]-1]
                snp_id  = (raw_id == "." || isempty(raw_id)) ? "$chrom:$pos_int" : raw_id

                cm_vcf  = _parse_cm(line, tab[7]+1, tab[8]-1)

                cm_val = if !isnothing(cursor)
                    _lookup_cm!(cursor, chrom, pos_int)
                elseif !isnan(cm_vcf)
                    cm_vcf
                else
                    Float64(pos_int)   # fallback: physical position as genetic position
                end

                # Write .map line
                write(mf, chrom);  write(mf, '\t')
                write(mf, snp_id); write(mf, '\t')
                print(mf, cm_val); write(mf, '\t')
                print(mf, pos_int); write(mf, '\n')

                # Write .hap line: all haplotypes space-separated
                i      = tab[9] + 1
                n_line = length(line)
                h_done = 0
                @inbounds while h_done < n_haps && i + 2 <= n_line
                    h_done > 0 && write(hf, UInt8(' '))
                    write(hf, line[i]   == '1' ? UInt8('1') : UInt8('0'))
                    write(hf, UInt8(' '))
                    write(hf, line[i+2] == '1' ? UInt8('1') : UInt8('0'))
                    h_done += 2
                    i += 4
                end
                # Edge: last sample when the line ends without trailing tab
                if h_done < n_haps && i <= n_line
                    h_done > 0 && write(hf, UInt8(' '))
                    write(hf, line[i] == '1' ? UInt8('1') : UInt8('0'))
                end
                write(hf, UInt8('\n'))
            end
        end
    end
    end
    return nothing
end
