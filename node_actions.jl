"""Такт симуляции: диссонанс, выстрелы, оракул, апдейты, резонанс, смерть."""

const SUCCESS_HISTORY_CAP = 50

function consecutive_failures_from_end(hist::Vector{Tuple{BigInt, Bool}})::Int
    c = 0
    for i in length(hist):-1:1
        if hist[i][2]
            break
        end
        c += 1
    end
    return c
end

function global_strategy_weights(nodes::Vector{Node})::Dict{Symbol, Float64}
    acc = Dict{Symbol, Float64}(s => 0.0 for s in STRATEGIES)
    cnt = 0
    for node in nodes
        node.hp <= 0 && continue
        cnt += 1
        for s in STRATEGIES
            acc[s] += get(node.weights, s, 0.0)
        end
    end
    if cnt == 0
        return Dict{Symbol, Float64}(s => 1.0 for s in STRATEGIES)
    end
    return Dict{Symbol, Float64}(s => acc[s] / cnt for s in STRATEGIES)
end

function sample_strategy(rng::AbstractRNG, w::Dict{Symbol, Float64})::Symbol
    total = sum(w[s] for s in STRATEGIES)
    total <= 0 && return rand(rng, STRATEGIES)
    r = rand(rng) * total
    acc = 0.0
    for s in STRATEGIES
        acc += w[s]
        if r <= acc
            return s
        end
    end
    return STRATEGIES[end]
end

function effective_shot_strategy(rng::AbstractRNG, node::Node, gw::Dict{Symbol, Float64})::Symbol
    if rand(rng) >= 0.1
        return node.strategy
    end
    borrowed = sample_strategy(rng, gw)
    return borrowed == node.strategy ? node.strategy : borrowed
end

const MAX_SCARS_STORED = 1500

function median_suffering_scars(scars::Vector{Scar})::Float64
    isempty(scars) && return 0.0
    xs = Float64[s.suffering for s in scars]
    m = length(xs)
    isodd(m) && return partialsort!(xs, (m + 1) ÷ 2)
    lo = partialsort!(xs, m ÷ 2:(m ÷ 2) + 1)
    return (lo[1] + lo[2]) / 2
end

function interesting_scar_intervals(scars::Vector{Scar})::Vector{Tuple{BigInt, BigInt}}
    isempty(scars) && return Tuple{BigInt, BigInt}[]
    med = median_suffering_scars(scars)
    thresh = max(5.0, med)
    out = Tuple{BigInt, BigInt}[]
    for s in scars
        s.suffering > thresh || continue
        push!(out, (s.n_start, s.n_end))
    end
    return out
end

function near_interesting_jump_area(n::BigInt, jump_step::Int, intervals::Vector{Tuple{BigInt, BigInt}})::Bool
    j = big(jump_step)
    tw = 2 * j
    for (a, b) in intervals
        lo, hi = min(a, b), max(a, b)
        if n >= lo && n <= hi
            return true
        end
        dist_edge = min(abs(n - lo), abs(n - hi))
        if dist_edge <= tw
            return true
        end
    end
    return false
end

function clamp_to_range(node::Node, n::BigInt)::BigInt
    max(min(n, node.n_range_end), node.n_range_start)
end

function rand_offset_in_span(rng::AbstractRNG, span::BigInt)::BigInt
    span <= 0 && return big(0)
    bits = ndigits(span, base=2)
    mask = (big(1) << bits) - 1
    while true
        x = big(0)
        for _ in 1:cld(bits, 64)
            x = (x << 64) | rand(rng, UInt64)
        end
        x = x & mask
        x <= span && return x
    end
end

const MAX_NODES_ALIVE = 150

"""Оставляет до `MAX_NODES_ALIVE` узлов с наибольшим hp (без шрамов — защита от раздувания популяции)."""
function trim_population_if_needed!(state::SimulationState)
    n = length(state.nodes)
    n <= MAX_NODES_ALIVE && return
    sort!(state.nodes, by = x -> x.hp, rev = true)
    resize!(state.nodes, MAX_NODES_ALIVE)
end

function next_residue_candidate(lo::BigInt, hi::BigInt, mod_::Int, val::Int, from::BigInt)::Union{Nothing, BigInt}
    m = mod_
    if m <= 0
        return nothing
    end
    if hi <= typemax(Int) && lo >= 0 && from >= 0
        lo_i = Int(lo)
        hi_i = Int(hi)
        from_i = Int(max(lo, from))
        r = mod(val, m)
        rem = mod(from_i, m)
        delta = mod(r - rem, m)
        cand_i = from_i + delta
        return cand_i <= hi_i ? big(cand_i) : nothing
    end
    mb = BigInt(m)
    r = mod(BigInt(val), mb)
    start_search = max(lo, from)
    rem = mod(start_search, mb)
    delta = mod(r - rem, mb)
    cand = start_search + delta
    return cand <= hi ? cand : nothing
end

function compute_jump_step(rng::AbstractRNG, node::Node, intervals::Vector{Tuple{BigInt, BigInt}})::BigInt
    jump_step = rand(rng) < 0.1 ? 1000 : 10_000
    isempty(intervals) && return big(jump_step)
    if near_interesting_jump_area(node.current_n, jump_step, intervals)
        jump_step = max(1, jump_step ÷ 10)
    end
    return big(jump_step)
end

function fire_one_beam!(rng::AbstractRNG, node::Node, gw::Dict{Symbol, Float64}, intervals::Vector{Tuple{BigInt, BigInt}})::Beam
    strat = effective_shot_strategy(rng, node, gw)
    rm = node.residue_mod
    rv = node.residue_val

    if strat === :residue && rm <= 0
        rm = rand(rng, collect(RESIDUE_MODS))
        rv = rand(rng, 0:(rm - 1))
        node.residue_mod = rm
        node.residue_val = rv
    end

    if strat === :linear
        node.current_n = clamp_to_range(node, node.current_n + 1)
        n = node.current_n
    elseif strat === :jump
        step = compute_jump_step(rng, node, intervals)
        node.current_n = clamp_to_range(node, node.current_n + step)
        n = node.current_n
    elseif strat === :residue
        cand = next_residue_candidate(node.n_range_start, node.n_range_end, rm, rv, node.current_n)
        if cand === nothing
            cand = next_residue_candidate(node.n_range_start, node.n_range_end, rm, rv, node.n_range_start)
        end
        if cand === nothing
            n = clamp_to_range(node, node.current_n)
        else
            node.current_n = cand
            n = cand
        end
    else # :random
        span = node.n_range_end - node.n_range_start
        if span < 0
            n = clamp_to_range(node, node.current_n)
        else
            off = rand_offset_in_span(rng, span)
            n = clamp_to_range(node, node.n_range_start + off)
            node.current_n = n
        end
    end

    return Beam(node.id, n, strat, rm, rv, false)
end

function ranges_close_or_overlap(a_lo::BigInt, a_hi::BigInt, b_lo::BigInt, b_hi::BigInt)::Bool
    lo_a, hi_a = min(a_lo, a_hi), max(a_lo, a_hi)
    lo_b, hi_b = min(b_lo, b_hi), max(b_lo, b_hi)
    if hi_a >= lo_b && hi_b >= lo_a
        return true
    end
    gap = max(lo_a, lo_b) - min(hi_a, hi_b)
    w1 = hi_a - lo_a + 1
    w2 = hi_b - lo_b + 1
    thresh = max(big(0), (min(w1, w2)) ÷ 10)
    return gap <= thresh
end

function push_history!(node::Node, entry::Tuple{BigInt, Bool})
    push!(node.success_history, entry)
    while length(node.success_history) > SUCCESS_HISTORY_CAP
        popfirst!(node.success_history)
    end
end

function apply_dissonance!(node::Node)
    node.hp <= 0 && return
    cf = consecutive_failures_from_end(node.success_history)
    D = 1.0 + min(10.0, cf * 0.1)
    node.suffering += D
    node.hp -= D
end

"""Один такт. Возвращает `true`, если найдено простое в оракуле."""
function simulation_tick!(rng::AbstractRNG, state::SimulationState)::Bool
    empty!(state.beam_pool)
    trim_population_if_needed!(state)
    gw = global_strategy_weights(state.nodes)
    intervals = interesting_scar_intervals(state.scars)

    for node in state.nodes
        apply_dissonance!(node)
    end

    for node in state.nodes
        node.hp <= 0 && continue
        beam = fire_one_beam!(rng, node, gw, intervals)
        push!(state.beam_pool, beam)
    end

    state.shots_total += length(state.beam_pool)

    found = false
    for beam in state.beam_pool
        if beam.n in state.oracle
            beam.success = true
            found = true
        end
    end

    id_to_node = Dict(n.id => n for n in state.nodes)
    for beam in state.beam_pool
        src = get(id_to_node, beam.source_id, nothing)
        src === nothing && continue
        if beam.success
            push_history!(src, (beam.n, true))
            src.suffering = 0.0
            src.hp = 100.0
            src.weights[beam.strategy] = get(src.weights, beam.strategy, 1.0) * 1.5
        else
            push_history!(src, (beam.n, false))
            src.suffering += 1.0
            src.hp -= 1.0
            src.weights[beam.strategy] = get(src.weights, beam.strategy, 1.0) * 0.95
        end
    end

    found && return true

    process_resonance!(rng, state, id_to_node)
    process_death!(state)
    return false
end

function process_resonance!(rng::AbstractRNG, state::SimulationState, id_to_node::Dict{Int, Node})
    beams = state.beam_pool
    n = length(beams)
    used = falses(n)
    hybrids_this_tick = 0
    max_hybrids = 10
    for i in 1:n
        hybrids_this_tick >= max_hybrids && break
        length(state.nodes) > MAX_NODES_ALIVE && break
        used[i] && continue
        bi = beams[i]
        bi.success && continue
        bi.strategy !== :residue && continue
        for j in (i + 1):n
            used[j] && continue
            bj = beams[j]
            bj.success && continue
            bj.strategy !== :residue && continue
            bi.source_id == bj.source_id && continue
            bi.residue_mod != bj.residue_mod && continue
            bi.residue_val != bj.residue_val && continue
            ni = id_to_node[bi.source_id]
            nj = id_to_node[bj.source_id]
            ranges_close_or_overlap(ni.n_range_start, ni.n_range_end, nj.n_range_start, nj.n_range_end) || continue

            lo = min(ni.n_range_start, nj.n_range_start)
            hi = max(ni.n_range_end, nj.n_range_end)
            hybrid_jump = rand(rng) < 0.25
            hybrid_strat = hybrid_jump ? :jump : :residue
            state.next_node_id += 1
            hid = state.next_node_id
            h_rm = bi.residue_mod
            h_rv = bi.residue_val
            h_cur = if hybrid_strat === :residue
                c = next_residue_candidate(lo, hi, h_rm, h_rv, lo)
                c === nothing ? lo : c
            else
                lo
            end
            hybrid = Node(
                hid,
                state.k,
                lo,
                hi,
                hybrid_strat,
                h_rm,
                h_rv,
                h_cur,
                50.0,
                0.0,
                Tuple{BigInt, Bool}[],
                Dict{Symbol, Float64}(s => 1.0 for s in STRATEGIES),
            )
            copy!(hybrid.weights, ni.weights)
            for s in STRATEGIES
                hybrid.weights[s] = (get(hybrid.weights, s, 1.0) + get(nj.weights, s, 1.0)) / 2
            end

            ni.suffering = 0.0
            nj.suffering = 0.0
            ni.hp += 10.0
            nj.hp += 10.0
            ni.weights[:residue] = get(ni.weights, :residue, 1.0) * 1.5
            nj.weights[:residue] = get(nj.weights, :residue, 1.0) * 1.5

            push!(state.nodes, hybrid)
            state.resonance_counter += 1
            hybrids_this_tick += 1
            used[i] = used[j] = true
            break
        end
    end
end

function process_death!(state::SimulationState)
    alive = Node[]
    for node in state.nodes
        if node.hp > 0
            push!(alive, node)
            continue
        end
        push!(
            state.scars,
            Scar(
                node.k,
                node.n_range_start,
                node.n_range_end,
                node.strategy,
                node.residue_mod,
                node.residue_val,
                node.suffering,
            ),
        )
        while length(state.scars) > MAX_SCARS_STORED
            popfirst!(state.scars)
        end
        state.dead_counter += 1
    end
    state.nodes = alive
end
