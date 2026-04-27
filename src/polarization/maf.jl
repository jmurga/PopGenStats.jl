using CodecZlib

struct MafSequence
    species::String
    chrom::String
    start::Int
    size::Int
    strand::Char
    src_size::Int
    text::Vector{UInt8}
end

struct MafBlock
    score::Union{Nothing,Float32}
    sequences::Vector{MafSequence}
end

"""Open a MAF file (plain or .gz) and return an IO stream."""
function open_maf(path::AbstractString)
    io = open(path, "r")
    if endswith(lowercase(path), ".gz")
        return GzipDecompressorStream(io)
    end
    return io
end

"""Split src field into species and chrom; expects "species.chrom" format."""
function split_src(src::AbstractString)
    i = findfirst(==('.'), src)
    if i === nothing
        return src, ""
    end
    return src[1:i-1], src[i+1:end]
end

mutable struct MafIterator
    io::IO
    buffer::Vector{String}
    eof::Bool
end

function MafIterator(path::AbstractString)
    MafIterator(open_maf(path), String[], false)
end

function Base.iterate(it::MafIterator, state=nothing)
    it.eof && return nothing

    block_sequences = MafSequence[]
    block_score = nothing

    while true
        line = nothing
        if !isempty(it.buffer)
            line = popfirst!(it.buffer)
        else
            if eof(it.io)
                it.eof = true
                break
            end
            line = readline(it.io)
        end

        if isempty(strip(line))
            if !isempty(block_sequences)
                return MafBlock(block_score, block_sequences), nothing
            else
                continue
            end
        end

        if startswith(line, "a")
            # a score=... pass=...
            score = parse_maf_score(line)
            block_score = score
            continue
        end

        parts = split(strip(line))
        if !isempty(parts) && parts[1] == "s"
            if length(parts) != 7
                continue
            end
            src = parts[2]
            sp, chr = split_src(src)
            start = parse(Int, parts[3])
            size = parse(Int, parts[4])
            strand = parts[5][1]
            src_size = parse(Int, parts[6])
            text = Vector{UInt8}(parts[7])
            push!(block_sequences, MafSequence(sp, chr, start, size, strand, src_size, text))
        end
    end

    if !isempty(block_sequences)
        return MafBlock(block_score, block_sequences), nothing
    end

    return nothing
end

function parse_maf_score(line::AbstractString)
    parts = split(strip(line))
    for p in parts[2:end]
        if startswith(p, "score=")
            val = split(p, "=")[2]
            return Float32(parse(Float64, val))
        end
    end
    return nothing
end

"""Return reference sequence for a block (first sequence)."""
function ref_sequence(block::MafBlock)
    return block.sequences[1]
end

"""Scan MAF to collect species list (all sequences) and contig order (reference only)."""
function scan_maf_metadata(path::AbstractString)
    species = String[]
    species_set = Dict{String,Bool}()
    contigs = String[]
    contig_set = Dict{String,Bool}()

    for block in MafIterator(path)
        if isempty(block.sequences)
            continue
        end
        ref = block.sequences[1]
        if !haskey(contig_set, ref.chrom)
            contig_set[ref.chrom] = true
            push!(contigs, ref.chrom)
        end
        for seq in block.sequences
            if !haskey(species_set, seq.species)
                species_set[seq.species] = true
                push!(species, seq.species)
            end
        end
    end

    return species, contigs
end
