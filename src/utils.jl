# ##############################################################################
# Windowing stats (first approach, need to parallelize)
# ##############################################################################
"""
Internal helper to slice various inputs.
- If it's a Matrix, slice columns.
- If it's a Vector, slice elements.
- If it's anything else (like an Integer constant), leave it alone.
"""
function slice_input(input, i, j)
    if input isa AbstractMatrix
        return view(input, :, i:j)
    elseif input isa AbstractVector
        return view(input, i:j)
    else
        return input # Return constant as-is (e.g., min_sites)
    end
end

function snp_windows(f::Function, inputs, positions::AbstractVector{<:Integer}; w_size::Int=400, step::Int=100)
    n = length(positions)
    args = inputs isa Tuple ? inputs : (inputs,)
    col_name = Symbol(nameof(f)) # e.g., :tajima_d

    return Channel(function(c)
        for i in 1:step:(n - w_size + 1)
            j = i + w_size - 1
            center = positions[i + div(w_size, 2)]
            current_slices = map(x -> slice_input(x, i, j), args)
            val = f(current_slices...)

            # Create a NamedTuple where the statistic name IS the key
            put!(c, (; start=positions[i], stop=positions[j], center=center, col_name => val))
        end
    end)
end

function bp_windows(f::Function, inputs, positions::AbstractVector{<:Integer}; w_size_bp::Int=1_000_000, step_bp::Int=100_000)
    max_pos = positions[end]
    args = inputs isa Tuple ? inputs : (inputs,)
    col_name = Symbol(nameof(f))

    return Channel(function(c)
        win_start = positions[1]
        while win_start <= max_pos
            win_end = win_start + w_size_bp
            i = searchsortedfirst(positions, win_start)
            j = searchsortedlast(positions, win_end)

            if (j - i + 1) >= 2
                center = win_start + div(w_size_bp, 2)
                current_slices = map(x -> slice_input(x, i, j), args)
                val = f(current_slices...)

                # The (; key => value) syntax creates a NamedTuple with a dynamic key
                put!(c, (; start=win_start, stop=win_end, center=center, col_name => val))
            end
            win_start += step_bp
            win_start >= max_pos && break
        end
    end)
end

"""
Windowed statistics
"""
function windowed_scan(f::Function,
                       data::Tuple,
                       positions::AbstractVector{<:Integer};
                       mode::Symbol=:snp,
                       w_size::Int=400,
                       step::Int=100,
                       w_size_bp::Int=1_000_000,
                       step_bp::Int=100_000)

    _iterator = if mode == :bp
        bp_windows(f, data, positions; w_size_bp=w_size_bp, step_bp=step_bp)
    else
        snp_windows(f, data, positions; w_size=w_size, step=step)
    end
    return collect(_iterator)
end
