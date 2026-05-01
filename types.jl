"""Структуры данных симуляции Nodes (см. AGENTS.md)."""

const KNOWN_K = big(10223)
const KNOWN_PRIME_N = big(31_172_165)

const STRATEGIES = (:linear, :jump, :residue, :random)
const RESIDUE_MODS = (24, 36, 48, 60)

mutable struct Node
    id::Int
    k::BigInt
    n_range_start::BigInt
    n_range_end::BigInt
    strategy::Symbol
    residue_mod::Int
    residue_val::Int
    current_n::BigInt
    hp::Float64
    suffering::Float64
    success_history::Vector{Tuple{BigInt, Bool}}
    weights::Dict{Symbol, Float64}
end

struct Scar
    k::BigInt
    n_start::BigInt
    n_end::BigInt
    strategy::Symbol
    residue_mod::Int
    residue_val::Int
    suffering::Float64
end

mutable struct Beam
    source_id::Int
    n::BigInt
    strategy::Symbol
    residue_mod::Int
    residue_val::Int
    success::Bool
end

mutable struct SimulationState
    nodes::Vector{Node}
    scars::Vector{Scar}
    oracle::Set{BigInt}
    k::BigInt
    resonance_counter::Int
    dead_counter::Int
    beam_pool::Vector{Beam}
    skin::Matrix{Float64}
    shots_total::Int
    next_node_id::Int
end
