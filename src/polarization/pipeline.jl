using CodecZlib
using Logging
using Printf

mutable struct BlockCursor
    block::MafBlock
    col_idx::Int
    ref_pos::Int
end

function reset_cursor(block::MafBlock)
    ref = ref_sequence(block)
    return BlockCursor(block, 0, ref.start)
end

function block_ref_range(block::MafBlock)
    ref = ref_sequence(block)
    return ref.chrom, ref.start, ref.start + ref.size
end

function is_gap_byte(b::UInt8)
    return b == UInt8('-') || b == UInt8('.')
end

function format_duration_ns(ns::Integer)
    if ns < 1_000_000
        return @sprintf("%.3fus", ns / 1e3)
    elseif ns < 1_000_000_000
        return @sprintf("%.3fms", ns / 1e6)
    else
        return @sprintf("%.3fs", ns / 1e9)
    end
end

function format_float_vec(v)
    return join([@sprintf("%.4f", Float64(x)) for x in v], ", ")
end

"""Advance cursor to target pos (0-based) within current block; return col index or -1."""
function find_col!(cursor::BlockCursor, target_pos::Int)
    ref_text = ref_sequence(cursor.block).text
    while cursor.col_idx < length(ref_text)
        b = ref_text[cursor.col_idx+1]
        if !is_gap_byte(b)
            if cursor.ref_pos == target_pos
                return cursor.col_idx
            end
            cursor.ref_pos += 1
        end
        cursor.col_idx += 1
    end
    return -1
end

function coord_vector(seq_text::Vector{UInt8}, start::Int, size::Int)
    out = Vector{Int32}(undef, length(seq_text))
    pos = start
    n_bases = 0
    for i in eachindex(seq_text)
        if seq_text[i] == UInt8('-')
            out[i] = -1
        else
            out[i] = Int32(pos)
            pos += 1
            n_bases += 1
        end
    end
    @assert n_bases == size
    @assert pos == start + size
    return out
end

"""Build per-block coordinate vectors for each sequence."""
function build_block_positions(block::MafBlock)
    pos_vecs = Vector{Vector{Int32}}(undef, length(block.sequences))
    for (i, seq) in enumerate(block.sequences)
        pos_vecs[i] = coord_vector(seq.text, seq.start, seq.size)
    end
    return pos_vecs
end

function parse_outgroups_ordered(s::AbstractString)
    out = String[]
    seen = Dict{String,Bool}()
    for raw in split(s, ',')
        name = strip(raw)
        isempty(name) && continue
        if !haskey(seen, name)
            seen[name] = true
            push!(out, name)
        end
    end
    return out
end

function vcf_basename(path::AbstractString)
    if endswith(path, ".vcf.gz")
        return replace(path, ".vcf.gz" => "")
    elseif endswith(path, ".vcf")
        return replace(path, ".vcf" => "")
    else
        return path
    end
end

"""Streaming merge-join between VCF and MAF."""
function stream_vcf_maf(maf_path::AbstractString, vcf_path::AbstractString, contig_order::Dict{String,Int}, callback)
    maf_iter = MafIterator(maf_path)
    block_state = iterate(maf_iter)
    block = block_state === nothing ? nothing : block_state[1]
    cursor = block === nothing ? nothing : reset_cursor(block)

    header_lines = read_vcf_header_lines(vcf_path)
    callback(:header, header_lines)

    reader = open_vcf_reader(vcf_path)
    for record in reader
        chrom = VCF.chrom(record)
        pos0 = VCF.pos(record) - 1

        if !haskey(contig_order, chrom)
            callback(:skip, record)
            continue
        end

        target_contig = contig_order[chrom]

        while block !== nothing
            block_chrom, block_start, block_end = block_ref_range(block)
            if !haskey(contig_order, block_chrom)
                block_state = iterate(maf_iter)
                block = block_state === nothing ? nothing : block_state[1]
                cursor = block === nothing ? nothing : reset_cursor(block)
                continue
            end
            block_contig = contig_order[block_chrom]

            if block_contig < target_contig || (block_contig == target_contig && block_end <= pos0)
                block_state = iterate(maf_iter)
                block = block_state === nothing ? nothing : block_state[1]
                cursor = block === nothing ? nothing : reset_cursor(block)
                continue
            end
            break
        end

        if block === nothing
            callback(:eof, record)
            continue
        end

        block_chrom, block_start, block_end = block_ref_range(block)
        if block_chrom != chrom || pos0 < block_start || pos0 >= block_end
            callback(:no_block, record)
            continue
        end

        col = find_col!(cursor, pos0)
        if col < 0
            callback(:no_col, record)
            continue
        end

        callback(:record, record, block, col)
    end

    close(reader)
end

"""Main polarization pipeline."""
function polarize(maf_path::AbstractString, vcf_path::AbstractString; outgroup::AbstractString, method::PolarizationMethod=Kimura, nrandom::Int=10)
    species, contigs = scan_maf_metadata(maf_path)
    contig_order = Dict{String,Int}()
    for (i, c) in enumerate(contigs)
        contig_order[c] = i
    end

    species_index = Dict{String,Int}()
    for (i, sp) in enumerate(species)
        species_index[sp] = i
    end

    outgroup_names = parse_outgroups_ordered(outgroup)
    outgroup_idx = [get(species_index, name, 0) for name in outgroup_names]
    n_outgroup = length(outgroup_names)
    n_species = length(species)

    base = vcf_basename(vcf_path)
    polarized_vcf = base * ".polarized.vcf.gz"
    est_sfs = base * ".est_sfs.txt"
    usfs = base * ".usfs.txt"
    p_anc = base * ".p_anc.txt"

    method_label = string(method)
    @info "Running $(method_label) polarization. Polarized alleles will be written at \"$(polarized_vcf)\""
    count_start = time_ns()
    total_variants = count_vcf_records(vcf_path)
    @info "Time to count variants: $(format_duration_ns(time_ns() - count_start))"
    report_every = total_variants > 1_000_000 ? 1_000_000 : (total_variants >= 100_000 ? 100_000 : 10_000)

    refspecies = isempty(species) ? "ref" : species[1]
    positions_path = joinpath(dirname(vcf_path), string(refspecies, "_positions.tsv.gz"))

    vcf_out_io = GzipCompressorStream(open(polarized_vcf, "w"))

    if method == Parsimony
        action = "Polarizing"
        @info "$(action) variants 0/$(total_variants)"
        pol_start = time_ns()
        let processed = 0
            handler = (tag, args...) -> begin
                if tag != :header
                    processed += 1
                    if processed % report_every == 0 || processed == total_variants
                        @info "$(action) variants $(processed)/$(total_variants)"
                    end
                end

                if tag == :header
                    header = args[1]
                    for line in header.meta
                        write(vcf_out_io, line, '\n')
                    end
                    write(vcf_out_io, header.header_line, '\n')
                elseif tag == :record
                    record, block, col = args
                    out_set = Set{String}()
                    for seq in block.sequences
                        if seq.species in outgroup_names
                            base = Char(seq.text[col+1])
                            push!(out_set, string(base))
                        end
                    end
                    if length(out_set) > 1
                        return
                    end

                    ac = info_get_int(record, "AC")
                    af = info_get_float(record, "AF")
                    an = info_get_int(record, "AN")
                    if ac === nothing || af === nothing || an === nothing
                        return
                    end

                    altv = VCF.alt(record)
                    alt = isempty(altv) ? "N" : altv[1]
                    if alt in out_set
                        line = swapped_record_line(record, ac, af, an)
                        write(vcf_out_io, line, '\n')
                    else
                        write(vcf_out_io, record_to_string(record), '\n')
                    end
                end
            end
            stream_vcf_maf(maf_path, vcf_path, contig_order, handler)
        end
        pol_elapsed = time_ns() - pol_start
        @info "Time to polarize variants: $(format_duration_ns(pol_elapsed))"
        close(vcf_out_io)
        return
    end

    collected = CollectedData()
    est_io = open(est_sfs, "w")
    pos_io = GzipCompressorStream(open(positions_path, "w"))
    write(pos_io, "ref_contig\tref_pos")
    for sp in species
        write(pos_io, "\t", sp)
    end
    write(pos_io, "\n")

    action = "Collecting"
    @info "$(action) variants 0/$(total_variants)"
    collect_start = time_ns()

    let last_block_key = ("", -1, -1),
        last_pos_vecs = Vector{Vector{Int32}}(),
        row_bases = fill('N', n_species),
        row_chrom = fill("", n_species),
        row_pos = fill(Int32(-1), n_species),
        row_strand = fill(false, n_species),
        out_bases = Vector{Nuc}(undef, n_outgroup),
        ingroup_counts = zeros(Int, 4),
        processed = 0

        handler = (tag, args...) -> begin
            if tag != :header
                processed += 1
                if processed % report_every == 0 || processed == total_variants
                    @info "$(action) variants $(processed)/$(total_variants)"
                end
            end

            if tag == :header
                header = args[1]
                for line in header.meta
                    write(vcf_out_io, line, '\n')
                end
                write(vcf_out_io, header.header_line, '\n')
            elseif tag == :record
                record, block, col = args

                ac = info_get_int(record, "AC")
                af = info_get_float(record, "AF")
                an = info_get_int(record, "AN")
                if ac === nothing || af === nothing || an === nothing
                    return
                end

                ref_base = base_from_str(VCF.ref(record))
                altv = VCF.alt(record)
                alt = isempty(altv) ? "N" : altv[1]
                alt_base = base_from_str(alt)
                if ref_base == N || alt_base == N
                    return
                end

                n_total = UInt16(an)
                n_alt = UInt16(max(ac, 0))
                n_ref = UInt16(n_total - n_alt)

                major, minor, n_major = if n_ref >= n_alt
                    (ref_base, alt_base, n_ref)
                else
                    (alt_base, ref_base, n_alt)
                end

                block_chrom, block_start, block_end = block_ref_range(block)
                if (block_chrom, block_start, block_end) != last_block_key
                    last_pos_vecs = build_block_positions(block)
                    last_block_key = (block_chrom, block_start, block_end)
                end

                fill!(row_bases, 'N')
                fill!(row_chrom, "")
                fill!(row_pos, Int32(-1))
                fill!(row_strand, false)

                @inbounds for (i, seq) in enumerate(block.sequences)
                    idx = get(species_index, seq.species, 0)
                    idx == 0 && continue
                    row_bases[idx] = Char(seq.text[col+1])
                    row_chrom[idx] = seq.chrom
                    row_pos[idx] = last_pos_vecs[i][col+1]
                    row_strand[idx] = seq.strand == '-'
                end

                n_missing = 0
                @inbounds for i in 1:n_outgroup
                    idx = outgroup_idx[i]
                    if idx == 0
                        out_bases[i] = N
                        n_missing += 1
                    else
                        b = base_from_char(row_bases[idx])
                        out_bases[i] = b
                        b == N && (n_missing += 1)
                    end
                end
                if n_missing > 1
                    return
                end

                fill!(ingroup_counts, 0)
                idx_ref = base_to_index(ref_base)
                idx_alt = base_to_index(alt_base)
                if idx_ref >= 0
                    ingroup_counts[idx_ref+1] = Int(n_ref)
                end
                if idx_alt >= 0
                    ingroup_counts[idx_alt+1] = Int(n_alt)
                end

                write(est_io, string(ingroup_counts[1], ",", ingroup_counts[2], ",", ingroup_counts[3], ",", ingroup_counts[4]))
                for b in out_bases
                    c = base_to_counts(b)
                    write(est_io, "\t", c[1], ",", c[2], ",", c[3], ",", c[4])
                end
                write(est_io, "\n")

                key = ConfigKey(major, minor, n_major, n_total, Tuple(out_bases))
                add_site!(collected, key)

                write(pos_io, VCF.chrom(record), "\t", string(VCF.pos(record)))
                for i in 1:n_species
                    write(pos_io, "\t", row_chrom[i], ",", row_pos[i], ",", row_bases[i], ",", row_strand[i])
                end
                write(pos_io, "\n")
            end
        end

        stream_vcf_maf(maf_path, vcf_path, contig_order, handler)
    end

    collect_elapsed = time_ns() - collect_start
    @info "Time to collected $(collected.n_sites_total) total sites: $(format_duration_ns(collect_elapsed)) ($(length(collected.configs)) unique configs)"

    close(est_io)
    close(pos_io)

    variant_configs = ConfigRow[]
    for (k, m) in collected.configs
        minor_state = k.n_major == k.n_total ? Int16(-1) : Int16(k.minor)
        out_states = base_to_states(collect(k.outgroups))
        push!(variant_configs, ConfigRow(Int16(k.major), minor_state, k.n_major, k.n_total, out_states, m))
    end

    seed = rand(Int)
    fit_start = time_ns()
    fit = fit_substitution_model(variant_configs, n_outgroup, method, nrandom, seed)
    fit_elapsed = time_ns() - fit_start

    kappa_val = fit.kappa === nothing ? 0.0 : Float64(fit.kappa)
    kappa_str = @sprintf("%.4f", kappa_val)
    k_str = format_float_vec(fit.branch_k)
    r6_str = fit.r6_rates === nothing ? "None" : format_float_vec(fit.r6_rates)
    @info "Stage 1 fit: method=$(fit.method) n_outgroups=$(fit.n_outgroups)\n\tNLL = $(fit.nll)\n\tk   = $(kappa_str)\n\tK     = [$(k_str)]\n\tr6    = [$(r6_str)]"
    @info "Time fit rates: $(format_duration_ns(fit_elapsed))"

    stage2_start = time_ns()
    stage2 = fit_usfs_minor_count(variant_configs, n_outgroup, fit)

    usfs_io = open(usfs, "w")
    write(usfs_io, "dac,sfs\n")
    for (i, v) in enumerate(stage2.expected_derived_counts)
        write(usfs_io, string(i - 1, ",", v), "\n")
    end
    close(usfs_io)
    stage2_elapsed = time_ns() - stage2_start
    @info "Time to estimate uSFS: $(format_duration_ns(stage2_elapsed))"

    panc_io = open(p_anc, "w")
    write(panc_io, "0 sites ", string(collected.n_sites_total), "\n")
    write(panc_io, "0 model ", string(fit.method), "\n")
    write(panc_io, "0 ML ", string(-fit.nll), "\n")
    write(panc_io, "0 Rates: ", string(fit.branch_k), "\n")
    if fit.kappa !== nothing
        write(panc_io, "0 kappa ", string(fit.kappa), "\n")
    end
    write(panc_io, "0 Chrom Pos P-major-ancestral P-trees[...]\n")

    polarize_total = Int(collected.n_sites_total)
    polarize_report_every = polarize_total > 1_000_000 ? 1_000_000 : (polarize_total >= 100_000 ? 100_000 : 10_000)
    @info "Polarizing variants 0/$(polarize_total)"
    polarize_start = time_ns()

    let idx_counter = 0,
        row_bases2 = fill('N', n_species),
        out_bases2 = Vector{Nuc}(undef, n_outgroup),
        cache = build_branch_transition_cache(fit),
        processed = 0

        handler = (tag, args...) -> begin
            if tag == :record
                record, block, col = args

                ac = info_get_int(record, "AC")
                af = info_get_float(record, "AF")
                an = info_get_int(record, "AN")
                if ac === nothing || af === nothing || an === nothing
                    return
                end

                ref_base = base_from_str(VCF.ref(record))
                altv = VCF.alt(record)
                alt = isempty(altv) ? "N" : altv[1]
                alt_base = base_from_str(alt)
                if ref_base == N || alt_base == N
                    return
                end

                fill!(row_bases2, 'N')
                @inbounds for seq in block.sequences
                    idx = get(species_index, seq.species, 0)
                    idx == 0 && continue
                    row_bases2[idx] = Char(seq.text[col+1])
                end

                n_missing = 0
                @inbounds for i in 1:n_outgroup
                    idx = outgroup_idx[i]
                    if idx == 0
                        out_bases2[i] = N
                        n_missing += 1
                    else
                        b = base_from_char(row_bases2[idx])
                        out_bases2[i] = b
                        b == N && (n_missing += 1)
                    end
                end
                if n_missing > 1
                    return
                end

                est = posterior_ancestral_per_site(ac, af, an, VCF.ref(record), alt, out_bases2, cache, stage2)
                processed += 1
                if processed % polarize_report_every == 0 || processed == polarize_total
                    @info "Polarizing variants $(processed)/$(polarize_total)"
                end
                idx_counter += 1
                write(panc_io, string(idx_counter, " ", VCF.chrom(record), " ", VCF.pos(record), " ", est.p_major_anc))
                for v in est.pt
                    write(panc_io, " ", string(v))
                end
                write(panc_io, "\n")

                if est.swap
                    line = swapped_record_line(record, ac, af, an)
                    write(vcf_out_io, line, "\n")
                else
                    write(vcf_out_io, record_to_string(record), "\n")
                end
            end
        end

        stream_vcf_maf(maf_path, vcf_path, contig_order, handler)
    end

    polarize_elapsed = time_ns() - polarize_start
    @info "Time to polarize variants: $(format_duration_ns(polarize_elapsed))"

    close(panc_io)
    close(vcf_out_io)
end
