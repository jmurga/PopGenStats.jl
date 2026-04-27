# Need to update with HTSlib wrapper to easily swap alleles.

using CodecZlib
using VariantCallFormat

const VCF = VariantCallFormat.VCF

struct VcfHeaderLines
    meta::Vector{String}
    header_line::String
end

"""Open a VCF file (plain or .gz) and return an IO stream."""
function open_vcf_stream(path::AbstractString)
    io = open(path, "r")
    if endswith(lowercase(path), ".gz")
        return GzipDecompressorStream(io)
    end
    return io
end

"""Read raw VCF header lines for output (meta + #CHROM line)."""
function read_vcf_header_lines(path::AbstractString)
    io = open_vcf_stream(path)
    meta = String[]
    header_line = ""
    for line in eachline(io)
        if startswith(line, "##")
            push!(meta, line)
            continue
        end
        if startswith(line, "#CHROM")
            header_line = line
            break
        end
    end
    close(io)
    return VcfHeaderLines(meta, header_line)
end

"""Open a VariantCallFormat VCF reader from a path (plain or .gz)."""
function open_vcf_reader(path::AbstractString)
    io = open_vcf_stream(path)
    return VCF.Reader(io)
end

function count_vcf_records(path::AbstractString; bufsize::Int=1 << 20)
    isgz = endswith(lowercase(path), ".gz")

    fio = open(path, "r")
    io = isgz ? GzipDecompressorStream(fio) : fio

    try
        # ---- Skip header lines (start with '#') ----
        while !eof(io)
            line = readline(io)
            if !startswith(line, "#")
                # We consumed the first record line already
                n = 1

                buf = Vector{UInt8}(undef, bufsize)
                lastbyte = UInt8(0)
                sawbytes = false

                # ---- Count '\n' in the remainder ----
                while !eof(io)
                    nb = readbytes!(io, buf)
                    nb == 0 && break

                    sawbytes = true
                    lastbyte = buf[nb]

                    @inbounds @simd for i in 1:nb
                        n += (buf[i] == 0x0a)  # '\n'
                    end
                end

                # If the last line doesn't end in '\n', it is another record
                if sawbytes && lastbyte != 0x0a
                    n += 1
                end

                return n
            end
        end

        # File contained only header (or was empty)
        return 0

    finally
        # Close gzip stream first (if used), then file IO
        if isgz
            close(io)
            close(fio)
        else
            close(fio)
        end
    end
end

"""Extract info vector from a record."""
info_vec(record) = VCF.info(record)

function info_get(record, key::AbstractString)
    key_str = String(key)
    if VCF.hasinfo(record, key_str)
        return VCF.info(record, key_str)
    end
    return nothing
end

function info_get(info::Vector{Pair{String,String}}, key::AbstractString)
    for (k, v) in info
        if k == key
            return v
        end
    end
    return nothing
end

function info_set!(info::Vector{Pair{String,String}}, key::AbstractString, value::AbstractString)
    for i in eachindex(info)
        if info[i].first == key
            info[i] = key => value
            return
        end
    end
    push!(info, key => value)
end

function info_get_int(info::Vector{Pair{String,String}}, key::AbstractString)
    v = info_get(info, key)
    v === nothing && return nothing
    try
        return parse(Int, split(v, ',')[1])
    catch
        return nothing
    end
end

function info_get_int(record, key::AbstractString)
    v = info_get(record, key)
    v === nothing && return nothing
    isempty(v) && return nothing
    i = findfirst(==(','), v)
    s = i === nothing ? v : SubString(v, 1, i - 1)
    try
        return parse(Int, s)
    catch
        return nothing
    end
end

function info_get_float(info::Vector{Pair{String,String}}, key::AbstractString)
    v = info_get(info, key)
    v === nothing && return nothing
    try
        return Float32(parse(Float64, split(v, ',')[1]))
    catch
        return nothing
    end
end

function info_get_float(record, key::AbstractString)
    v = info_get(record, key)
    v === nothing && return nothing
    isempty(v) && return nothing
    i = findfirst(==(','), v)
    s = i === nothing ? v : SubString(v, 1, i - 1)
    try
        return Float32(parse(Float64, s))
    catch
        return nothing
    end
end

function info_to_string(info::Vector{Pair{String,String}})
    isempty(info) && return "."
    parts = String[]
    for (k, v) in info
        if v == ""
            push!(parts, k)
        else
            push!(parts, string(k, "=", v))
        end
    end
    return join(parts, ';')
end

function swap_gt(gt::AbstractString)
    if gt == "." || gt == "./." || gt == ".|."
        return gt
    end
    sep = occursin('|', gt) ? '|' : '/'
    alleles = split(gt, sep)
    for i in eachindex(alleles)
        if alleles[i] == "0"
            alleles[i] = "1"
        elseif alleles[i] == "1"
            alleles[i] = "0"
        end
    end
    return join(alleles, sep)
end

function maybe_swap_genotypes(format::Vector{String}, genotypes::Vector{Vector{String}})
    gt_idx = findfirst(==("GT"), format)
    gt_idx === nothing && return genotypes
    for sample in genotypes
        if length(sample) >= gt_idx
            sample[gt_idx] = swap_gt(sample[gt_idx])
        end
    end
    return genotypes
end

function safe_ids(record)
    try
        ids = VCF.id(record)
        return ids === missing ? String[] : ids
    catch
        return String[]
    end
end

"""Serialize a record with optional overrides."""
function record_to_string(record;
    ref_override::Union{Nothing,String}=nothing,
    alt_override::Union{Nothing,Vector{String}}=nothing,
    info_override::Union{Nothing,Vector{Pair{String,String}}}=nothing,
    format_override::Union{Nothing,Vector{String}}=nothing,
    genotype_override::Union{Nothing,Vector{Vector{String}}}=nothing,
)
    chrom = VCF.chrom(record)
    pos = VCF.pos(record)
    ids = safe_ids(record)
    ref = ref_override === nothing ? VCF.ref(record) : ref_override
    altv = alt_override === nothing ? VCF.alt(record) : alt_override
    qual = VCF.qual(record)
    filt = VCF.filter(record)
    info = info_override === nothing ? VCF.info(record) : info_override
    fmt = format_override === nothing ? VCF.format(record) : format_override
    gts = genotype_override === nothing ? VCF.genotype(record) : genotype_override

    id_field = isempty(ids) ? "." : join(ids, ";")
    alt_field = isempty(altv) ? "." : join(altv, ",")
    qual_field = qual === missing ? "." : string(qual)
    filter_field = isempty(filt) ? "." : join(filt, ";")
    info_field = info_to_string(info)

    fields = String[chrom, string(pos), id_field, ref, alt_field, qual_field, filter_field, info_field]

    if !isempty(fmt)
        push!(fields, join(fmt, ':'))
        for sample in gts
            push!(fields, join(sample, ':'))
        end
    end

    return join(fields, '\t')
end

"""Return serialized line with REF/ALT swapped and AC/AF/GT updated."""
function swapped_record_line(record, ac::Int, af::Float32, an::Int)
    ref = VCF.ref(record)
    altv = VCF.alt(record)
    alt = isempty(altv) ? "N" : altv[1]

    info = copy(VCF.info(record))
    ac_swapped = an - ac
    af_swapped = Float32(1.0) - af
    info_set!(info, "AC", string(ac_swapped))
    info_set!(info, "AF", string(af_swapped))

    fmt = VCF.format(record)
    gts = deepcopy(VCF.genotype(record))
    if !isempty(fmt)
        gts = maybe_swap_genotypes(fmt, gts)
    end

    return record_to_string(record;
        ref_override=alt,
        alt_override=[ref],
        info_override=info,
        format_override=fmt,
        genotype_override=gts,
    )
end
