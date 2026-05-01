"""Точка входа: симуляция Nodes (см. AGENTS.md)."""

using Random

include("types.jl")
include("oracle.jl")
include("node_actions.jl")
include("visualization.jl")

function default_weights()::Dict{Symbol, Float64}
    Dict{Symbol, Float64}(s => 1.0 for s in STRATEGIES)
end

function nodes_near_known_prime(rng::AbstractRNG, ids::UnitRange{Int})::Vector{Node}
    nodes = Node[]
    half = big(8000)
    lo = KNOWN_PRIME_N - half
    hi = KNOWN_PRIME_N + half
    for id in ids
        strat = :linear
        rm = 0
        rv = 0
        cur = KNOWN_PRIME_N - big(rand(rng, 5:120))
        push!(
            nodes,
            Node(id, KNOWN_K, lo, hi, strat, rm, rv, cur, 400.0, 0.0, Tuple{BigInt, Bool}[], default_weights()),
        )
    end
    return nodes
end

"""Инициализация узлов. При `wide_ranges=true` часть диапазонов охватывает область вокруг известного `n` (демо)."""
function init_nodes(rng::AbstractRNG, count::Int; wide_ranges::Bool = false)::Vector{Node}
    nodes = Node[]
    hi_lim = 100_000_000
    next_id = 1
    if wide_ranges
        band_n = min(15, count)
        append!(nodes, nodes_near_known_prime(rng, next_id:(next_id + band_n - 1)))
        next_id += band_n
    end
    for id in next_id:count
        if wide_ranges && rand(rng) < 0.65
            lo_i = rand(rng, 18_000_000:34_000_000)
            hi_i = rand(rng, lo_i:hi_lim)
            lo, hi = big(lo_i), big(hi_i)
        else
            a = rand(rng, 1:hi_lim)
            b = rand(rng, 1:hi_lim)
            lo_i, hi_i = minmax(a, b)
            lo, hi = big(lo_i), big(hi_i)
        end
        strat = rand(rng, STRATEGIES)
        rm = strat === :residue ? rand(rng, collect(RESIDUE_MODS)) : 0
        rv = strat === :residue ? rand(rng, 0:(rm - 1)) : 0
        push!(
            nodes,
            Node(
                id,
                KNOWN_K,
                lo,
                hi,
                strat,
                rm,
                rv,
                lo,
                100.0,
                0.0,
                Tuple{BigInt, Bool}[],
                default_weights(),
            ),
        )
    end
    return nodes
end

function build_state(rng::AbstractRNG; node_count::Int = 100, wide_ranges::Bool = false)::SimulationState
    oracle = build_oracle()
    nodes = init_nodes(rng, node_count; wide_ranges)
    max_id = maximum(n.id for n in nodes; init = 0)
    SimulationState(
        nodes,
        Scar[],
        oracle,
        KNOWN_K,
        0,
        0,
        Beam[],
        empty_skin_matrix(),
        0,
        max_id,
    )
end

function run_simulation!(rng::AbstractRNG, state::SimulationState; max_ticks::Int = 100_000)::Symbol
    ticks_since_skin = 0
    skin_beams = Tuple{BigInt, Symbol, Int, Int, Bool}[]
    skin_scars_buf = Scar[]
    skin_res = 0

    for _ in 1:max_ticks
        isempty(state.nodes) && return :extinct

        rc0 = state.resonance_counter
        s0 = length(state.scars)
        found = simulation_tick!(rng, state)
        skin_res += state.resonance_counter - rc0
        append!(skin_scars_buf, view(state.scars, (s0 + 1):length(state.scars)))
        for b in state.beam_pool
            push!(skin_beams, (b.n, b.strategy, b.residue_mod, b.residue_val, b.success))
        end
        ticks_since_skin += 1
        if ticks_since_skin >= 100
            update_skin!(state, skin_beams, skin_scars_buf, skin_res)
            empty!(skin_beams)
            empty!(skin_scars_buf)
            skin_res = 0
            ticks_since_skin = 0
        end

        found && return :found
    end
    return :max_ticks
end

function parse_cli_args()
    seed = 42
    max_ticks = 100_000
    wide = false
    for a in ARGS
        if startswith(a, "--rng-seed=")
            seed = parse(Int, split(a, '=', limit = 2)[2])
        elseif startswith(a, "--max-ticks=")
            max_ticks = parse(Int, split(a, '=', limit = 2)[2])
        elseif a == "--wide-ranges"
            wide = true
        end
    end
    env_wide = get(ENV, "NODES_WIDE_RANGES", "")
    if env_wide in ("1", "true", "yes")
        wide = true
    end
    return seed, max_ticks, wide
end

function main()
    seed, max_ticks, wide = parse_cli_args()
    rng = Random.Xoshiro(seed)
    state = build_state(rng; wide_ranges = wide)
    outcome = run_simulation!(rng, state; max_ticks = max_ticks)

    Y = state.shots_total

    if outcome === :found
        n_hit = KNOWN_PRIME_N
        for b in state.beam_pool
            if b.success
                n_hit = b.n
                break
            end
        end
        println("Найдено простое! n = $(n_hit). Проверено всего $(Y) кандидатов (полный перебор: 31 млн)")
        return 0
    elseif outcome === :extinct
        println("Популяция узлов вымерла. Проверено всего $(Y) кандидатов. Простое не найдено.")
        return 1
    else
        println("Достигнут лимит тактов. Проверено всего $(Y) кандидатов. Простое не найдено.")
        return 2
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
