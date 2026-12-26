using JET, NeuralOperators, SciMLTesting, Test

run_qa(NeuralOperators)

@testset "Transolver3 type stability" begin
    using Lux, Random

    model = Transolver3(
        2, 1; hidden_channels = 4, num_layers = 2, num_heads = 2, num_slices = 3
    )
    ps, st = Lux.setup(Xoshiro(0), model)
    x = rand(Float32, 5, 2, 1)
    tiles = (x[1:2, :, :], x[3:5, :, :])
    states = physical_states(model, tiles, ps, st)

    JET.@test_opt target_modules = (NeuralOperators,) model(x, ps, st)
    JET.@test_opt target_modules = (NeuralOperators,) model(tiles, ps, st)
    JET.@test_opt target_modules = (NeuralOperators,) physical_states(model, tiles, ps, st)
    JET.@test_opt target_modules = (NeuralOperators,) model((x, states), ps, st)
end
