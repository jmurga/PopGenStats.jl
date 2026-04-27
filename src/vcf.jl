"""

HTSlib wrapper for VCF/BCF to iterate, swap alleles and writing.
Assuming biallelic alleles. Just mutate REF,ALT,AC,AF and genotypes

Exploiting ccall through claude code to mimic a simpler cyvcf2 version in julia.

"""

#=export VCFReader, VCFWriter, VCFRecord,
       chrom, pos, pos1, id, ref, alt, qual, filter_ids,
       samples, n_samples, nrecords,
       genotypes, genotypes_raw, is_phased,
       info_int, info_float, info_string, info_flag,
       format_int, format_float,
       swap_alleles!, update_genotypes!, update_info_int!, update_info_float!,
       update_alleles!, write_record, eachvariant=#

using htslib_jll: libhts

# ##############################################################################
# Constants
# ##############################################################################

const HtsFile = Ptr{Cvoid}
const BcfHdr = Ptr{Cvoid}
const BcfRec = Ptr{Cvoid}

const BCF_UN_STR = Cint(1)
const BCF_UN_FLT = Cint(2)
const BCF_UN_INFO = Cint(4)
const BCF_UN_SHR = Cint(1 | 2 | 4)
const BCF_UN_FMT = Cint(8)
const BCF_UN_ALL = Cint(1 | 2 | 4 | 8)

const BCF_HT_FLAG = Cint(0)
const BCF_HT_INT = Cint(1)
const BCF_HT_REAL = Cint(2)
const BCF_HT_STR = Cint(3)

bcf_gt_allele(v::Int32) = (v >> 1) - Int32(1)
bcf_gt_is_missing(v::Int32) = (v == Int32(0)) | (v == Int32(1))
bcf_gt_is_phased(v::Int32) = (v & Int32(1)) == Int32(1)
bcf_gt_unphased(a::Integer) = Int32((a + 1) << 1)
bcf_gt_phased(a::Integer) = Int32(((a + 1) << 1) | 1)

const BCF_INT32_VECTOR_END = Int32(-2147483647)
const BCF_INT32_MISSING = Int32(-2147483648)

# ##############################################################################
# bcf1_t struct layout (htslib ≥ 1.10, 64-bit)
# ##############################################################################
@inline _rid(rec::BcfRec) = unsafe_load(Ptr{Int32}(rec + 16))
@inline _pos(rec::BcfRec) = unsafe_load(Ptr{Int64}(rec))
@inline _qual(rec::BcfRec) = unsafe_load(Ptr{Float32}(rec + 20))
@inline _n_allele(rec::BcfRec) = (unsafe_load(Ptr{UInt32}(rec + 24)) >> 16) % UInt16
@inline _n_sample(rec::BcfRec) = (unsafe_load(Ptr{UInt32}(rec + 28)) >> 8) % UInt32

@inline _d_id_ptr(rec::BcfRec) = unsafe_load(Ptr{Ptr{UInt8}}(rec + 120))
@inline _d_allele_ptr(rec::BcfRec) = unsafe_load(Ptr{Ptr{Ptr{UInt8}}}(rec + 136))
@inline _d_n_flt(rec::BcfRec) = unsafe_load(Ptr{Cint}(rec + 104))
@inline _d_flt_ptr(rec::BcfRec) = unsafe_load(Ptr{Ptr{Cint}}(rec + 112))

# ##############################################################################
# ccall wrappers — ONLY exported symbols
# ##############################################################################
_hts_open(path, mode) = ccall((:hts_open, libhts), HtsFile, (Cstring, Cstring), path, mode)
_hts_close(fp) = ccall((:hts_close, libhts), Cint, (HtsFile,), fp)
_hts_set_threads(fp, n) = ccall((:hts_set_threads, libhts), Cint, (HtsFile, Cint), fp, Cint(n))
_bcf_hdr_read(fp) = ccall((:bcf_hdr_read, libhts), BcfHdr, (HtsFile,), fp)
_bcf_hdr_write(fp, hdr) = ccall((:bcf_hdr_write, libhts), Cint, (HtsFile, BcfHdr), fp, hdr)
_bcf_hdr_destroy(hdr) = ccall((:bcf_hdr_destroy, libhts), Cvoid, (BcfHdr,), hdr)
_bcf_hdr_dup(hdr) = ccall((:bcf_hdr_dup, libhts), BcfHdr, (BcfHdr,), hdr)
_bcf_init() = ccall((:bcf_init, libhts), BcfRec, ())
_bcf_destroy(rec) = ccall((:bcf_destroy, libhts), Cvoid, (BcfRec,), rec)
_bcf_read(fp, hdr, rec) = ccall((:bcf_read, libhts), Cint, (HtsFile, BcfHdr, BcfRec), fp, hdr, rec)
_bcf_write(fp, hdr, rec) = ccall((:bcf_write, libhts), Cint, (HtsFile, BcfHdr, BcfRec), fp, hdr, rec)
_bcf_unpack(rec, which) = ccall((:bcf_unpack, libhts), Cint, (BcfRec, Cint), rec, which)

_bcf_hdr_id2int(hdr, type, id) = ccall((:bcf_hdr_id2int, libhts), Cint, (BcfHdr, Cint, Cstring), hdr, type, id)

function _bcf_hdr_fmt_text(hdr::BcfHdr)
    len = Ref(Cint(0))
    ptr = ccall((:bcf_hdr_fmt_text, libhts), Ptr{UInt8}, (BcfHdr, Cint, Ptr{Cint}), hdr, Cint(0), len)
    ptr == C_NULL && return ""
    s = unsafe_string(ptr, len[])
    Libc.free(ptr)
    s
end

function _bcf_get_info_values(hdr, rec, tag, dst, ndst, type)
    ccall((:bcf_get_info_values, libhts), Cint,
        (BcfHdr, BcfRec, Cstring, Ptr{Ptr{Cvoid}}, Ptr{Cint}, Cint),
        hdr, rec, tag, dst, ndst, type)
end

function _bcf_get_format_values(hdr, rec, tag, dst, ndst, type)
    ccall((:bcf_get_format_values, libhts), Cint,
        (BcfHdr, BcfRec, Cstring, Ptr{Ptr{Cvoid}}, Ptr{Cint}, Cint),
        hdr, rec, tag, dst, ndst, type)
end

function _bcf_update_info(hdr, rec, key, values, n, type)
    ccall((:bcf_update_info, libhts), Cint,
        (BcfHdr, BcfRec, Cstring, Ptr{Cvoid}, Cint, Cint),
        hdr, rec, key, values, Cint(n), type)
end

function _bcf_update_format(hdr, rec, key, values, n, type)
    ccall((:bcf_update_format, libhts), Cint,
        (BcfHdr, BcfRec, Cstring, Ptr{Cvoid}, Cint, Cint),
        hdr, rec, key, values, Cint(n), type)
end

function _bcf_update_alleles_str(hdr, rec, alleles_str)
    ccall((:bcf_update_alleles_str, libhts), Cint,
        (BcfHdr, BcfRec, Cstring), hdr, rec, alleles_str)
end

@inline _maybe_free(ptr) = (ptr != C_NULL && Libc.free(ptr); nothing)

# ##############################################################################
# Header parsing
# ##############################################################################

struct HeaderLookup
    contig_names::Vector{String}
    filter_id2name::Dict{Cint,String}
    sample_names::Vector{String}
end

function _parse_header(hdr::BcfHdr)
    text = _bcf_hdr_fmt_text(hdr)
    lines = split(text, '\n')

    contig_names = String[]
    for line in lines
        if startswith(line, "##contig=")
            m = match(r"ID=([^,>]+)", line)
            m !== nothing && push!(contig_names, String(m[1]))
        end
    end

    filter_id2name = Dict{Cint,String}()
    for line in lines
        if startswith(line, "##FILTER=")
            m = match(r"ID=([^,>]+)", line)
            if m !== nothing
                name = String(m[1])
                int_id = _bcf_hdr_id2int(hdr, Cint(0), name)
                int_id >= 0 && (filter_id2name[Cint(int_id)] = name)
            end
        end
    end
    pass_id = _bcf_hdr_id2int(hdr, Cint(0), "PASS")
    pass_id >= 0 && !haskey(filter_id2name, Cint(pass_id)) && (filter_id2name[Cint(pass_id)] = "PASS")

    sample_names = String[]
    for line in lines
        if startswith(line, "#CHROM")
            fields = split(line, '\t')
            length(fields) > 9 && (sample_names = String.(fields[10:end]))
            break
        end
    end

    HeaderLookup(contig_names, filter_id2name, sample_names)
end

# ##############################################################################
# VCFRecord — defined FIRST (others reference it)
# ##############################################################################

mutable struct VCFRecord
    hdr::BcfHdr
    rec::BcfRec
    lookup::HeaderLookup
    unpacked::Cint
end

@inline function _ensure!(v::VCFRecord, level::Cint)
    if (v.unpacked & level) != level
        _bcf_unpack(v.rec, level)
        v.unpacked |= level
    end
end

# ##############################################################################
# VCFReader
# ##############################################################################

mutable struct VCFReader
    fp::HtsFile
    hdr::BcfHdr
    rec::BcfRec
    lookup::HeaderLookup
    filename::String
    _nrecords::Int     # -1 = not yet counted
    _closed::Bool

    function VCFReader(filename::AbstractString)
        isfile(filename) || error("File not found: $filename")
        fp = _hts_open(filename, "r")
        fp == C_NULL && error("Cannot open: $filename")
        hdr = _bcf_hdr_read(fp)
        if hdr == C_NULL
            _hts_close(fp)
            error("Cannot read header: $filename")
        end
        rec = _bcf_init()
        if rec == C_NULL
            _bcf_hdr_destroy(hdr)
            _hts_close(fp)
            error("Cannot allocate record")
        end
        lookup = _parse_header(hdr)
        reader = new(fp, hdr, rec, lookup, String(filename), -1, false)
        finalizer(_close_reader!, reader)
        reader
    end
end

samples(r::VCFReader) = r.lookup.sample_names
n_samples(r::VCFReader) = length(r.lookup.sample_names)

"""
    nrecords(reader) → Int

Total number of variants. Counted once via a separate file handle on first call,
then cached. Does not affect the reader's iteration position.
"""
function nrecords(r::VCFReader)
    r._nrecords >= 0 && return r._nrecords

    fp2 = _hts_open(r.filename, "r")
    fp2 == C_NULL && error("Cannot reopen file for counting: $(r.filename)")
    hdr2 = _bcf_hdr_read(fp2)
    rec2 = _bcf_init()

    n = 0
    while _bcf_read(fp2, hdr2, rec2) >= 0
        n += 1
    end

    _bcf_destroy(rec2)
    _bcf_hdr_destroy(hdr2)
    _hts_close(fp2)

    r._nrecords = n
    n
end

function _close_reader!(r::VCFReader)
    r._closed && return
    r.rec != C_NULL && _bcf_destroy(r.rec)
    r.hdr != C_NULL && _bcf_hdr_destroy(r.hdr)
    r.fp != C_NULL && _hts_close(r.fp)
    r._closed = true
end
Base.close(r::VCFReader) = _close_reader!(r)

function Base.show(io::IO, r::VCFReader)
    ns = n_samples(r)
    nv = r._nrecords >= 0 ? ", $(r._nrecords) variants" : ""
    print(io, "VCFReader(", ns, " samples", nv, ", ", r._closed ? "closed" : "open", ")")
end

function Base.iterate(r::VCFReader, ::Nothing=nothing)
    r._closed && return nothing
    ret = _bcf_read(r.fp, r.hdr, r.rec)
    ret < 0 && return nothing
    (VCFRecord(r.hdr, r.rec, r.lookup, Cint(0)), nothing)
end

Base.IteratorSize(::Type{VCFReader}) = Base.SizeUnknown()
Base.eltype(::Type{VCFReader}) = VCFRecord

# ##############################################################################
# VCFWriter
# ##############################################################################

mutable struct VCFWriter
    fp::HtsFile
    hdr::BcfHdr
    _closed::Bool

    function VCFWriter(filename::AbstractString, reader::VCFReader)
        VCFWriter(filename, reader.hdr)
    end

    function VCFWriter(filename::AbstractString, src_hdr::BcfHdr)
        mode = if endswith(filename, ".bcf")
            "wb"
        elseif endswith(filename, ".vcf.gz") || endswith(filename, ".vcf.bgz")
            "wz"
        else
            "w"
        end

        fp = _hts_open(filename, mode)
        fp == C_NULL && error("Cannot open for writing: $filename")

        hdr = _bcf_hdr_dup(src_hdr)
        if hdr == C_NULL
            _hts_close(fp)
            error("Cannot duplicate header")
        end

        ret = _bcf_hdr_write(fp, hdr)
        if ret < 0
            _bcf_hdr_destroy(hdr)
            _hts_close(fp)
            error("Cannot write header")
        end

        writer = new(fp, hdr, false)
        finalizer(_close_writer!, writer)
        writer
    end
end

function _close_writer!(w::VCFWriter)
    w._closed && return
    w.hdr != C_NULL && _bcf_hdr_destroy(w.hdr)
    w.fp != C_NULL && _hts_close(w.fp)
    w._closed = true
end
Base.close(w::VCFWriter) = _close_writer!(w)
Base.show(io::IO, w::VCFWriter) = print(io, "VCFWriter(", w._closed ? "closed" : "open", ")")

function write_record(w::VCFWriter, v::VCFRecord)
    w._closed && error("Writer is closed")
    ret = _bcf_write(w.fp, w.hdr, v.rec)
    ret < 0 && error("bcf_write failed: $ret")
    nothing
end

# ##############################################################################
# VCFRecord — core accessors
# ##############################################################################

function chrom(v::VCFRecord)
    rid = Int(_rid(v.rec)) + 1
    @inbounds v.lookup.contig_names[rid]
end

pos(v::VCFRecord) = _pos(v.rec)
pos1(v::VCFRecord) = _pos(v.rec) + 1

function qual(v::VCFRecord)
    q = _qual(v.rec)
    isnan(q) ? missing : Float64(q)
end

function id(v::VCFRecord)
    _ensure!(v, BCF_UN_STR)
    ptr = _d_id_ptr(v.rec)
    ptr == C_NULL ? "." : unsafe_string(ptr)
end

function ref(v::VCFRecord)
    _ensure!(v, BCF_UN_STR)
    n = Int(_n_allele(v.rec))
    n == 0 && return ""
    allele_pp = _d_allele_ptr(v.rec)
    unsafe_string(unsafe_load(allele_pp, 1))
end

function alt(v::VCFRecord)
    _ensure!(v, BCF_UN_STR)
    n = Int(_n_allele(v.rec))
    n <= 1 && return String[]
    allele_pp = _d_allele_ptr(v.rec)
    [unsafe_string(unsafe_load(allele_pp, i)) for i in 2:n]
end

function filter_ids(v::VCFRecord)
    _ensure!(v, BCF_UN_FLT)
    n = Int(_d_n_flt(v.rec))
    n == 0 && return String[]
    flt_ptr = _d_flt_ptr(v.rec)
    result = Vector{String}(undef, n)
    @inbounds for i in 1:n
        fid = unsafe_load(flt_ptr, i)
        result[i] = get(v.lookup.filter_id2name, fid, "UNKNOWN_$fid")
    end
    result
end

n_samples(v::VCFRecord) = Int(_n_sample(v.rec))

function Base.show(io::IO, v::VCFRecord)
    _ensure!(v, BCF_UN_STR)
    a = alt(v)
    astr = isempty(a) ? "." : join(a, ",")
    print(io, "VCFRecord(", chrom(v), ":", pos1(v), " ", ref(v), ">", astr, ")")
end

# ##############################################################################
# INFO accessors
# ##############################################################################

function info_int(v::VCFRecord, tag::AbstractString)
    _ensure!(v, BCF_UN_INFO)
    dst = Ref(Ptr{Cvoid}(C_NULL))
    ndst = Ref(Cint(0))
    ret = _bcf_get_info_values(v.hdr, v.rec, tag, dst, ndst, BCF_HT_INT)
    ret <= 0 && (_maybe_free(dst[]); return nothing)
    ptr = Ptr{Int32}(dst[])
    result = Vector{Int32}(undef, ret)
    unsafe_copyto!(pointer(result), ptr, ret)
    Libc.free(dst[])
    length(result) == 1 ? result[1] : result
end

function info_float(v::VCFRecord, tag::AbstractString)
    _ensure!(v, BCF_UN_INFO)
    dst = Ref(Ptr{Cvoid}(C_NULL))
    ndst = Ref(Cint(0))
    ret = _bcf_get_info_values(v.hdr, v.rec, tag, dst, ndst, BCF_HT_REAL)
    ret <= 0 && (_maybe_free(dst[]); return nothing)
    ptr = Ptr{Float32}(dst[])
    result = Vector{Float64}(undef, ret)
    @inbounds for i in 1:ret
        result[i] = Float64(unsafe_load(ptr, i))
    end
    Libc.free(dst[])
    length(result) == 1 ? result[1] : result
end

function info_string(v::VCFRecord, tag::AbstractString)
    _ensure!(v, BCF_UN_INFO)
    dst = Ref(Ptr{Cvoid}(C_NULL))
    ndst = Ref(Cint(0))
    ret = _bcf_get_info_values(v.hdr, v.rec, tag, dst, ndst, BCF_HT_STR)
    ret <= 0 && (_maybe_free(dst[]); return nothing)
    result = unsafe_string(Ptr{UInt8}(dst[]), ret)
    Libc.free(dst[])
    result
end

function info_flag(v::VCFRecord, tag::AbstractString)
    _ensure!(v, BCF_UN_INFO)
    dst = Ref(Ptr{Cvoid}(C_NULL))
    ndst = Ref(Cint(0))
    ret = _bcf_get_info_values(v.hdr, v.rec, tag, dst, ndst, BCF_HT_FLAG)
    _maybe_free(dst[])
    ret == 1
end

# ##############################################################################
# FORMAT accessors
# ##############################################################################

function format_int(v::VCFRecord, tag::AbstractString)
    _ensure!(v, BCF_UN_FMT)
    dst = Ref(Ptr{Cvoid}(C_NULL))
    ndst = Ref(Cint(0))
    ret = _bcf_get_format_values(v.hdr, v.rec, tag, dst, ndst, BCF_HT_INT)
    ret <= 0 && (_maybe_free(dst[]); return nothing)
    ns = Int(_n_sample(v.rec))
    ptr = Ptr{Int32}(dst[])
    result = Vector{Int32}(undef, ret)
    unsafe_copyto!(pointer(result), ptr, ret)
    Libc.free(dst[])
    reshape(result, div(ret, ns), ns)
end

function format_float(v::VCFRecord, tag::AbstractString)
    _ensure!(v, BCF_UN_FMT)
    dst = Ref(Ptr{Cvoid}(C_NULL))
    ndst = Ref(Cint(0))
    ret = _bcf_get_format_values(v.hdr, v.rec, tag, dst, ndst, BCF_HT_REAL)
    ret <= 0 && (_maybe_free(dst[]); return nothing)
    ns = Int(_n_sample(v.rec))
    ptr = Ptr{Float32}(dst[])
    result = Vector{Float64}(undef, ret)
    @inbounds for i in 1:ret
        result[i] = Float64(unsafe_load(ptr, i))
    end
    Libc.free(dst[])
    reshape(result, div(ret, ns), ns)
end

# ##############################################################################
# Genotypes
# ##############################################################################

function genotypes(v::VCFRecord)
    _ensure!(v, BCF_UN_FMT)
    dst = Ref(Ptr{Cvoid}(C_NULL))
    ndst = Ref(Cint(0))
    ret = _bcf_get_format_values(v.hdr, v.rec, "GT", dst, ndst, BCF_HT_INT)
    ret <= 0 && (_maybe_free(dst[]); return nothing)
    ns = Int(_n_sample(v.rec))
    ploidy = div(ret, ns)
    result = Matrix{Int8}(undef, ploidy, ns)
    ptr = Ptr{Int32}(dst[])
    @inbounds for i in 1:ret
        val = unsafe_load(ptr, i)
        if bcf_gt_is_missing(val)
            result[i] = Int8(-1)
        elseif val == BCF_INT32_VECTOR_END
            result[i] = Int8(-2)
        else
            result[i] = Int8(bcf_gt_allele(val))
        end
    end
    Libc.free(dst[])
    result
end

function genotypes_raw(v::VCFRecord)
    _ensure!(v, BCF_UN_FMT)
    dst = Ref(Ptr{Cvoid}(C_NULL))
    ndst = Ref(Cint(0))
    ret = _bcf_get_format_values(v.hdr, v.rec, "GT", dst, ndst, BCF_HT_INT)
    ret <= 0 && (_maybe_free(dst[]); return nothing)
    result = Vector{Int32}(undef, ret)
    unsafe_copyto!(pointer(result), Ptr{Int32}(dst[]), ret)
    Libc.free(dst[])
    result
end

function is_phased(v::VCFRecord)
    _ensure!(v, BCF_UN_FMT)
    dst = Ref(Ptr{Cvoid}(C_NULL))
    ndst = Ref(Cint(0))
    ret = _bcf_get_format_values(v.hdr, v.rec, "GT", dst, ndst, BCF_HT_INT)
    ret <= 0 && (_maybe_free(dst[]); return nothing)
    ns = Int(_n_sample(v.rec))
    ploidy = div(ret, ns)
    phased = BitVector(undef, ns)
    ptr = Ptr{Int32}(dst[])
    @inbounds for s in 1:ns
        idx = (s - 1) * ploidy + 2
        phased[s] = idx <= ret && bcf_gt_is_phased(unsafe_load(ptr, idx))
    end
    Libc.free(dst[])
    phased
end

# ##############################################################################
# Field update
# ##############################################################################

function update_genotypes!(v::VCFRecord, gt::Vector{Int32})
    ret = _bcf_update_format(v.hdr, v.rec, "GT", pointer(gt), length(gt), BCF_HT_INT)
    ret < 0 && error("bcf_update_format(GT) failed: $ret")
    nothing
end

function update_info_int!(v::VCFRecord, tag::AbstractString, values::Vector{Int32})
    ret = _bcf_update_info(v.hdr, v.rec, tag, pointer(values), length(values), BCF_HT_INT)
    ret < 0 && error("bcf_update_info($tag) failed: $ret")
    nothing
end
update_info_int!(v::VCFRecord, tag::AbstractString, value::Integer) =
    update_info_int!(v, tag, Int32[Int32(value)])

function update_info_float!(v::VCFRecord, tag::AbstractString, values::Vector{Float32})
    ret = _bcf_update_info(v.hdr, v.rec, tag, pointer(values), length(values), BCF_HT_REAL)
    ret < 0 && error("bcf_update_info($tag) failed: $ret")
    nothing
end
update_info_float!(v::VCFRecord, tag::AbstractString, value::AbstractFloat) =
    update_info_float!(v, tag, Float32[Float32(value)])

function update_alleles!(v::VCFRecord, ref_allele::AbstractString, alt_alleles::AbstractString...)
    allele_str = ref_allele * "," * join(alt_alleles, ",")
    ret = _bcf_update_alleles_str(v.hdr, v.rec, allele_str)
    ret < 0 && error("bcf_update_alleles_str failed: $ret")
    v.unpacked = Cint(0)
    nothing
end

# ##############################################################################
# swap_alleles!
# ##############################################################################

"""
    swap_alleles!(v)

Biallelic swap: REF↔ALT, GT 0↔1, AC=AN-AC, AF=1-AF.
Preserves phasing and missingness. Errors on multiallelic.
"""
function swap_alleles!(v::VCFRecord)
    _ensure!(v, BCF_UN_ALL)

    n_alt = length(alt(v))
    n_alt == 1 || error("swap_alleles! only supports biallelic (found $n_alt ALT)")

    old_ref = ref(v)
    old_alt = alt(v)[1]
    update_alleles!(v, old_alt, old_ref)

    raw = genotypes_raw(v)
    if raw !== nothing
        @inbounds for i in eachindex(raw)
            val = raw[i]
            (bcf_gt_is_missing(val) || val == BCF_INT32_VECTOR_END) && continue
            allele = bcf_gt_allele(val)
            phased = bcf_gt_is_phased(val)
            new_allele = allele == Int32(0) ? Int32(1) : allele == Int32(1) ? Int32(0) : allele
            raw[i] = phased ? bcf_gt_phased(new_allele) : bcf_gt_unphased(new_allele)
        end
        update_genotypes!(v, raw)
    end

    ac = info_int(v, "AC")
    an = info_int(v, "AN")
    if ac !== nothing && an !== nothing
        if ac isa Vector
            an_vec = an isa Vector ? an : fill(Int32(an), length(ac))
            update_info_int!(v, "AC", Int32[Int32(a - c) for (a, c) in zip(an_vec, ac)])
        else
            update_info_int!(v, "AC", Int32(an - ac))
        end
    end

    af = info_float(v, "AF")
    if af !== nothing
        if af isa Vector
            update_info_float!(v, "AF", Float32[Float32(1.0 - x) for x in af])
        else
            update_info_float!(v, "AF", Float32(1.0 - af))
        end
    end

    nothing
end

# ##############################################################################
# Convenience
# ##############################################################################

function eachvariant(f::Function, filename::AbstractString)
    reader = VCFReader(filename)
    try
        for v in reader
            f(v)
        end
    finally
        close(reader)
    end
end
