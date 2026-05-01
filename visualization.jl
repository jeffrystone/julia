"""Обновление матрицы «Кожи» в памяти (без Plots)."""

const SKIN_LOG_BINS = 64
const SKIN_N_CAP_LOG = log10(100_000_000 + 1)

function skin_row_table()::Vector{Tuple{Symbol, Int, Int}}
    rows = Tuple{Symbol, Int, Int}[]
    push!(rows, (:linear, 0, 0))
    push!(rows, (:jump, 0, 0))
    push!(rows, (:random, 0, 0))
    for m in RESIDUE_MODS
        for v in 0:(m - 1)
            push!(rows, (:residue, m, v))
        end
    end
    return rows
end

const SKIN_ROWS = skin_row_table()

function skin_row_index(strategy::Symbol, residue_mod::Int, residue_val::Int)::Int
    key = (strategy, residue_mod, residue_val)
    i = findfirst(==(key), SKIN_ROWS)
    i === nothing ? 1 : i
end

function log_n_bin(n::BigInt)::Int
    v = max(Float64(max(n, big(1)) + 1), nextfloat(1.0))
    x = log10(v)
    b = floor(Int, x / SKIN_N_CAP_LOG * SKIN_LOG_BINS) + 1
    return clamp(b, 1, SKIN_LOG_BINS)
end

"""
Обновляет `state.skin` по окну выстрелов за последние до 100 тактов.
`beams_window` — кортежи `(n, strategy, residue_mod, residue_val, success)`.
`new_scars` — шрамы, созданные за это окно.
`resonance_delta` — число резонансов за окно.
"""
function update_skin!(
    state::SimulationState,
    beams_window::Vector{<:Tuple},
    new_scars::Vector{Scar},
    resonance_delta::Int,
)::Nothing
    nrows = length(SKIN_ROWS)
    size(state.skin, 1) == nrows && size(state.skin, 2) == SKIN_LOG_BINS || return nothing

    for tup in beams_window
        n, strat, rm, rv, suc = tup[1], tup[2], tup[3], tup[4], tup[5]
        suc && continue
        ri = skin_row_index(strat, rm, rv)
        bi = log_n_bin(n)
        state.skin[ri, bi] += 1.0
    end

    for sc in new_scars
        ri = skin_row_index(sc.strategy, sc.residue_mod, sc.residue_val)
        mid = (sc.n_start + sc.n_end) ÷ 2
        bi = log_n_bin(mid)
        state.skin[ri, bi] += min(50.0, sc.suffering)
    end

    if resonance_delta > 0
        spike = 5.0 * resonance_delta
        for j in 1:SKIN_LOG_BINS
            state.skin[1, j] += spike
            state.skin[2, j] += spike
        end
    end
    return nothing
end

function empty_skin_matrix()::Matrix{Float64}
    zeros(Float64, length(SKIN_ROWS), SKIN_LOG_BINS)
end
