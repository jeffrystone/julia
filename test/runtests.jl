using Test

const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "main.jl"))

@testset "oracle" begin
    o = build_oracle()
    @test length(o) == 1
    @test KNOWN_PRIME_N in o
end

@testset "one tick invariants" begin
    rng = Random.Xoshiro(123)
    state = build_state(rng; node_count = 10)
    before = length(state.nodes)
    found = simulation_tick!(rng, state)
    @test !found # маловероятно попасть в дефолтный оракул за один такт
    @test length(state.beam_pool) == before
    @test state.shots_total == before
    @test size(state.skin, 2) == SKIN_LOG_BINS
    @test size(state.skin, 1) == length(SKIN_ROWS)
end

@testset "mini simulation finds planted n" begin
    rng = Random.Xoshiro(7)
    target = big(31)
    state = build_state(rng; node_count = 5)
    state.oracle = Set{BigInt}([target])
    for node in state.nodes
        node.strategy = :linear
        node.residue_mod = 0
        node.residue_val = 0
        node.n_range_start = big(1)
        node.n_range_end = big(100)
        node.current_n = big(29)
        node.hp = 500.0
    end
    outcome = run_simulation!(rng, state; max_ticks = 50)
    @test outcome === :found
    @test any(b.success && b.n == target for b in state.beam_pool)
    @test state.shots_total > 0
end

@testset "controlled extinction" begin
    rng = Random.Xoshiro(0)
    state = build_state(rng; node_count = 3)
    empty!(state.oracle)
    for node in state.nodes
        node.hp = 0.5
    end
    outcome = run_simulation!(rng, state; max_ticks = 5)
    @test outcome === :extinct
end

@testset "skin update" begin
    rng = Random.Xoshiro(1)
    state = build_state(rng; node_count = 1)
    beams = Tuple{BigInt, Symbol, Int, Int, Bool}[(big(10), :linear, 0, 0, false)]
    scars = Scar[]
    update_skin!(state, beams, scars, 1)
    @test sum(state.skin) > 0
end
