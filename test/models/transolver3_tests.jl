using NeuralOperators, Test
using NeuralOperators: PhysicsAttention, attend_states, deslice, slice_statistics

include("../shared_testsetup.jl")

# Moves every parameter away from its initial value, where the biases are zero. The
# temperatures are kept, since they divide the slice logits.
perturb(rng, p::AbstractArray, scale) = p .+ scale .* randn(rng, eltype(p), size(p))
function perturb(rng, ps::NamedTuple, scale)
    perturbed = map(keys(ps), values(ps)) do key, p
        return key === :temperature ? p : perturb(rng, p, scale)
    end
    return NamedTuple{keys(ps)}(perturbed)
end

softmax_reference(x) = exp.(x) ./ sum(exp, x)

# Physics-Attention as first defined for Transolver: every point is projected before it
# is sliced, and the states are mapped back to features after they are desliced. Written
# per batch, head and point. `x` is `(channels, points, batches)`.
function physics_attention_reference(layer, x, ps)
    C, N, B = size(x)
    H, G = layer.num_heads, layer.num_slices
    D = C ÷ H

    out = zeros(eltype(x), C, N, B)
    for b in 1:B, h in 1:H
        projected = [ps.state_weight[:, :, h] * x[:, n, b] .+ ps.state_bias[:, 1, h] for n in 1:N]
        weights = map(1:N) do n
            features = ps.feature_weight[:, h, :] * x[:, n, b] .+ ps.feature_bias[:, h]
            logits = ps.slice_weight * features .+ ps.slice_bias
            return softmax_reference(logits ./ ps.temperature[1, h, 1, 1])
        end

        tokens = map(1:G) do g
            mass = sum(weights[n][g] for n in 1:N)
            return sum(weights[n][g] .* projected[n] for n in 1:N) ./ (mass + 1.0e-5)
        end

        queries = [ps.query_weight * token for token in tokens]
        keys = [ps.key_weight * token for token in tokens]
        values = [ps.value_weight * token for token in tokens]
        attended = map(1:G) do g
            scores = softmax_reference([queries[g]' * keys[j] / sqrt(D) for j in 1:G])
            return sum(scores[j] .* values[j] for j in 1:G)
        end

        for n in 1:N
            desliced = sum(weights[n][g] .* attended[g] for g in 1:G)
            out[:, n, b] .+= ps.out_weight[:, :, h] * desliced
        end
    end
    return out .+ ps.out_bias
end

@testset "Transolver3" begin
    rng = StableRNG(12345)

    @testset "Constructor validation" begin
        @test_throws ArgumentError Transolver3(0, 1)
        @test_throws ArgumentError Transolver3(2, 0)
        @test_throws ArgumentError Transolver3(2, 1; hidden_channels = 0)
        @test_throws ArgumentError Transolver3(2, 1; num_layers = 0)
        @test_throws ArgumentError Transolver3(2, 1; num_heads = 0)
        @test_throws ArgumentError Transolver3(2, 1; hidden_channels = 8, num_heads = 3)
        @test_throws ArgumentError Transolver3(2, 1; num_slices = 0)
        @test_throws ArgumentError Transolver3(2, 1; mlp_ratio = 0)
    end

    setups = [
        (;
            name = "1D, one head",
            in_channels = 1, out_channels = 1, points = 9, batches = 3,
            kwargs = (; num_heads = 1, num_slices = 3),
        ),
        (;
            name = "2D with input function",
            in_channels = 3, out_channels = 2, points = 11, batches = 2,
            kwargs = (; num_heads = 2, num_slices = 5, mlp_ratio = 2),
        ),
        (;
            name = "3D, more slices than points",
            in_channels = 6, out_channels = 4, points = 5, batches = 1,
            kwargs = (; num_heads = 4, num_slices = 7),
        ),
    ]

    make_model(setup) = Transolver3(
        setup.in_channels, setup.out_channels;
        hidden_channels = 8, num_layers = 2, setup.kwargs...,
    )
    make_input(rng, T, setup) = rand(rng, T, setup.points, setup.in_channels, setup.batches)

    @testset "Forward pass: $(setup.name)" for setup in setups
        model = make_model(setup)
        ps, st = Lux.setup(rng, model)
        x = make_input(rng, Float32, setup)

        y, st_new = @inferred model(x, ps, st)
        @test size(y) == (setup.points, setup.out_channels, setup.batches)
        @test eltype(y) == Float32
        @test all(isfinite, y)
        @test st_new == st

        @testset "Float64" begin
            ps64, st64 = Lux.f64((ps, st))
            y64, _ = model(Lux.f64(x), ps64, st64)
            @test eltype(y64) == Float64
            @test y64 ≈ y atol = 1.0f-4 rtol = 1.0f-4
        end
    end

    @testset "Physics-Attention: $H heads, $G slices" for H in (1, 2, 4), G in (1, 5)
        layer = PhysicsAttention(8, H, G)
        ps, st = Lux.f64(Lux.setup(rng, layer))
        ps = perturb(rng, ps, 0.5)
        x = randn(rng, Float64, 8, 6, 2)

        sums, mass = slice_statistics(layer, x, ps)
        # The slice weights of a point sum to one in every head.
        @test sum(reshape(mass, G, H, 2); dims = 1) ≈ fill(6.0, 1, H, 2) rtol = 1.0e-10

        y = deslice(layer, x, attend_states(layer, sums, mass, ps), ps)
        @test y ≈ physics_attention_reference(layer, x, ps) rtol = 1.0e-10
    end

    @testset "Tiling: $(setup.name)" for setup in setups[1:2]
        model = make_model(setup)
        ps, st = Lux.f64(Lux.setup(rng, model))
        ps = perturb(rng, ps, 0.3)
        x = make_input(rng, Float64, setup)
        y, _ = model(x, ps, st)

        ranges = (1:4, 5:5, 6:setup.points)
        tiles = map(r -> x[r, :, :], ranges)

        ys, st_new = @inferred model(tiles, ps, st)
        @test ys isa NTuple{3, Array{Float64, 3}}
        @test st_new == st
        for (r, y_tile) in zip(ranges, ys)
            @test y_tile ≈ y[r, :, :] rtol = 1.0e-10
        end

        ys_vector, _ = @inferred model(collect(tiles), ps, st)
        @test ys_vector isa Vector{Array{Float64, 3}}
        @test all(ys_vector .≈ ys)
    end

    @testset "Decoupled inference: $(setup.name)" for setup in setups[1:2]
        model = make_model(setup)
        ps, st = Lux.f64(Lux.setup(rng, model))
        ps = perturb(rng, ps, 0.3)
        x = make_input(rng, Float64, setup)
        y, _ = model(x, ps, st)

        ranges = (1:4, 5:5, 6:setup.points)
        tiles = map(r -> x[r, :, :], ranges)

        states = @inferred physical_states(model, tiles, ps, st)
        H, G = setup.kwargs.num_heads, setup.kwargs.num_slices
        @test size(states) == (8, G * H, setup.batches, 2)

        # States cached from the whole mesh reproduce the output of the whole mesh.
        for r in (ranges..., 1:setup.points, [7, 2, 2])
            y_decoded, st_new = @inferred model((x[r, :, :], states), ps, st)
            @test y_decoded ≈ y[r, :, :] rtol = 1.0e-10
            @test st_new == st
        end

        # The states do not depend on how the mesh is split, or on the kind of iterable.
        @test physical_states(model, (x,), ps, st) ≈ states rtol = 1.0e-10
        @test physical_states(model, collect(tiles), ps, st) ≈ states rtol = 1.0e-10
        @test physical_states(model, (x[r, :, :] for r in ranges), ps, st) ≈ states rtol = 1.0e-10

        # States cached from a part of the mesh are those of a model run on that part.
        part = x[1:5, :, :]
        y_part, _ = model(part, ps, st)
        y_decoded, _ = model((part, physical_states(model, tiles[1:2], ps, st)), ps, st)
        @test y_decoded ≈ y_part rtol = 1.0e-10
        @test !(y_part ≈ y[1:5, :, :])

        @test_throws ArgumentError model((x, states[:, :, :, 1:1]), ps, st)
    end

    @testset "Point and batch structure" begin
        setup = setups[2]
        model = make_model(setup)
        ps, st = Lux.f64(Lux.setup(rng, model))
        ps = perturb(rng, ps, 0.3)
        x = make_input(rng, Float64, setup)
        y, _ = model(x, ps, st)

        perm = [3, 1, 4, 9, 11, 2, 8, 10, 5, 7, 6]
        y_perm, _ = model(x[perm, :, :], ps, st)
        @test y_perm ≈ y[perm, :, :] rtol = 1.0e-10

        y_single, _ = model(x[:, :, 2:2], ps, st)
        @test y_single ≈ y[:, :, 2:2] rtol = 1.0e-10

        # Every point of a sample is coupled to the others through the physical states.
        x_modified = copy(x)
        x_modified[1, :, 1] .+= 1
        y_modified, _ = model(x_modified, ps, st)
        @test y_modified[:, :, 2] ≈ y[:, :, 2] rtol = 1.0e-10
        @test !(y_modified[2:end, :, 1] ≈ y[2:end, :, 1])
    end

    @testset "Reactant compatibility" begin
        @test REACTANT_AVAILABLE || Sys.WORD_SIZE == 32

        if REACTANT_AVAILABLE
            xdev = reactant_device(; force = true)

            model = Transolver3(
                2, 1; hidden_channels = 4, num_layers = 2, num_heads = 2, num_slices = 3
            )
            ps, st = Lux.setup(rng, model)
            ps = perturb(rng, ps, 0.3f0)
            x = rand(rng, Float32, 7, 2, 2)
            tiles = (x[1:3, :, :], x[4:7, :, :])
            ps_ra, st_ra = (ps, st) |> xdev
            x_ra, tiles_ra = (x, tiles) |> xdev

            y, _ = model(x, ps, st)
            y_ra, _ = @jit model(x_ra, ps_ra, st_ra)
            @test y_ra |> cpu_device() ≈ y atol = 1.0f-3 rtol = 1.0f-3

            ys_ra, _ = @jit model(tiles_ra, ps_ra, st_ra)
            @test vcat((ys_ra |> cpu_device())...) ≈ y atol = 1.0f-3 rtol = 1.0f-3

            states_ra = @jit physical_states(model, tiles_ra, ps_ra, st_ra)
            y_decoded_ra, _ = @jit model((x_ra, states_ra), ps_ra, st_ra)
            @test y_decoded_ra |> cpu_device() ≈ y atol = 1.0f-3 rtol = 1.0f-3

            @testset "check gradients" begin
                ∂x_fd, ∂ps_fd = ∇sumabs2_finite_difference(model, x, ps, st)
                ∂x_ra, ∂ps_ra = ∇sumabs2_reactant(model, x_ra, ps_ra, st_ra)
                ∂x_ra, ∂ps_ra = (∂x_ra, ∂ps_ra) |> cpu_device()

                @test check_approx(∂x_fd, ∂x_ra; atol = 1.0f-2, rtol = 1.0f-2)
                @test check_approx(∂ps_fd, ∂ps_ra; atol = 1.0f-2, rtol = 1.0f-2)
            end
        end
    end
end
