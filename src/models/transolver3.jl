# All internal arrays are `(channels, points, batches)`, so that `Dense` and `LayerNorm`
# act on the first dimension. `Transolver3` permutes at its boundary. The sublayers are
# `Dense` and `LayerNorm`, which carry no state, so their returned states are dropped.

transolver_dense(mapping, activation = identity; init_bias = zeros32) = Dense(
    mapping, activation; init_weight = truncated_normal(; std = 0.02f0), init_bias
)

# Physics-Attention with `H = num_heads`, `D = channels ÷ H` and `G = num_slices`.
struct PhysicsAttention <: AbstractLuxLayer
    channels::Int
    num_heads::Int
    num_slices::Int
end

function LuxCore.initialparameters(rng::AbstractRNG, layer::PhysicsAttention)
    C, H, G = layer.channels, layer.num_heads, layer.num_slices
    D = C ÷ H
    init(dims...) = truncated_normal(rng, Float32, dims...; std = 0.02f0)
    return (;
        # Features to state tokens, one map per head.
        state_weight = init(D, C, H),
        state_bias = zeros32(D, 1, H),
        # Features to slice logits: `feature` per head, then `slice` shared by the heads.
        feature_weight = init(D, H, C),
        feature_bias = zeros32(D, H),
        slice_weight = init(G, D),
        slice_bias = zeros32(G),
        temperature = fill(0.5f0, 1, H, 1, 1),
        query_weight = init(D, D),
        key_weight = init(D, D),
        value_weight = init(D, D),
        # State tokens back to features, one map per head.
        out_weight = init(C, D, H),
        out_bias = zeros32(C),
    )
end

# Weight of every point on every slice, `(G * H, N, B)`. The two maps to the slice logits
# are fused into one `C -> G * H` matrix before they touch the points.
function slice_weights(layer::PhysicsAttention, x::AbstractArray{<:Any, 3}, ps)
    C, N, B = size(x)
    H, G = layer.num_heads, layer.num_slices
    weight = reshape(ps.slice_weight * reshape(ps.feature_weight, :, H * C), G * H, C)
    bias = ps.slice_weight * ps.feature_bias .+ ps.slice_bias
    logits = reshape(weight * reshape(x, C, N * B), G, H, N, B) .+ reshape(bias, G, H, 1, 1)
    return reshape(softmax(logits ./ ps.temperature; dims = 1), G * H, N, B)
end

# Unnormalized slice statistics of one tile: the weighted feature sums `(G * H, C, B)` and
# the slice masses `(G * H, 1, B)`. Both add up over the tiles of a mesh.
function slice_statistics(layer::PhysicsAttention, x::AbstractArray{<:Any, 3}, ps)
    weights = slice_weights(layer, x, ps)
    return batched_mul(weights, permutedims(x, (2, 1, 3))), sum(weights; dims = 2)
end

# Turns accumulated statistics into the attended states, already mapped back to features:
# `(C, G * H, B)`. Every step here costs time independent of the number of points.
function attend_states(layer::PhysicsAttention, sums, mass, ps)
    H, G = layer.num_heads, layer.num_slices
    C, B = size(sums, 2), size(sums, 3)
    D = C ÷ H
    # `(G * H, K, B)` to `(K, G * B, H)`: one matrix per head for `batched_mul`.
    per_head(a) = reshape(permutedims(reshape(a, G, H, :, B), (3, 1, 4, 2)), :, G * B, H)

    head_mass = per_head(mass)
    tokens = batched_mul(ps.state_weight, per_head(sums)) .+ ps.state_bias .* head_mass
    tokens = tokens ./ (head_mass .+ convert(eltype(head_mass), 1.0e-5))

    # `(D, G * B, H)` to `(D, 1, G, B, H)`: one sequence of `G` tokens per batch and head.
    flat_tokens = reshape(tokens, D, :)
    sequences(weight) = reshape(weight * flat_tokens, D, 1, G, B, H)
    attended = scaled_dot_product_attention(
        sequences(ps.query_weight), sequences(ps.key_weight), sequences(ps.value_weight)
    )

    states = batched_mul(ps.out_weight, reshape(attended, D, G * B, H))
    return reshape(permutedims(reshape(states, C, G, B, H), (1, 2, 4, 3)), C, G * H, B)
end

# Evaluates the attended states at the points of one tile.
function deslice(layer::PhysicsAttention, x::AbstractArray{<:Any, 3}, states, ps)
    return batched_mul(states, slice_weights(layer, x, ps)) .+ ps.out_bias
end

@concrete struct TransolverBlock <:
    AbstractLuxContainerLayer{(:attention_norm, :attention, :mlp_norm, :mlp)}
    attention_norm
    attention
    mlp_norm
    mlp
end

# The singleton makes `scale` and `bias` `(channels, 1, 1)`, the rank of the
# `(channels, points, batch)` input.
transolver_norm(channels) = LayerNorm((channels, 1); dims = 1)

function TransolverBlock(
        channels::Integer, num_heads::Integer, num_slices::Integer, mlp_ratio::Integer,
        activation,
    )
    inner = channels * mlp_ratio
    return TransolverBlock(
        transolver_norm(channels),
        PhysicsAttention(channels, num_heads, num_slices),
        transolver_norm(channels),
        Chain(
            transolver_dense(channels => inner, activation),
            transolver_dense(inner => channels),
        ),
    )
end

function tile_statistics(block::TransolverBlock, h, ps, st)
    x, _ = block.attention_norm(h, ps.attention_norm, st.attention_norm)
    return slice_statistics(block.attention, x, ps.attention)
end

# Attended states of a mesh given as a collection of tiles.
function block_states(block::TransolverBlock, hs, ps, st)
    sums, mass = mapreduce(h -> tile_statistics(block, h, ps, st), (a, b) -> a .+ b, hs)
    return attend_states(block.attention, sums, mass, ps.attention)
end

# Advances one tile through the block. Only `states` couples the tile to the rest of the
# mesh, and the slice weights are recomputed so that they are never held for all tiles.
function update_tile(block::TransolverBlock, h, states, ps, st)
    x, _ = block.attention_norm(h, ps.attention_norm, st.attention_norm)
    h = h .+ deslice(block.attention, x, states, ps.attention)
    x, _ = block.mlp_norm(h, ps.mlp_norm, st.mlp_norm)
    y, _ = block.mlp(x, ps.mlp, st.mlp)
    return h .+ y
end

@doc raw"""
    Transolver3(
        in_channels, out_channels;
        hidden_channels = 256, num_layers = 5, num_heads = 8, num_slices = 32,
        mlp_ratio = 1, activation = gelu
    ) -> Transolver3

Construct a Transolver-3 [1], a transformer for operator learning on unstructured meshes
with up to hundreds of millions of cells.

Each block softly assigns every point to `num_slices` slices, averages the features of a
slice into a physical state, applies self-attention among the physical states, and
distributes the result back to the points. The attention therefore costs time independent
of the number of points, and every other step is linear in it. The points interact only
through the physical states, which are sums over points. This allows a mesh to be
processed in tiles, and the physical states to be cached with [`physical_states`](@ref)
and decoded at any other set of points.

# Arguments

- `in_channels`: Number of channels of the points, usually their coordinates concatenated
  with the values of the input functions.
- `out_channels`: Number of channels of the output function.

# Keywords

- `hidden_channels = 256`: Width of the point features. Must be divisible by `num_heads`.
- `num_layers = 5`: Number of blocks.
- `num_heads = 8`: Number of attention heads. Each head has its own slices.
- `num_slices = 32`: Number of slices, and thus of physical states, per head.
- `mlp_ratio = 1`: Ratio of the hidden width of the multilayer perceptron of each block to
  `hidden_channels`.
- `activation = gelu`: Activation function. The reference implementation uses the exact
  form `NNlib.gelu_erf`.

# Returns

- A `Transolver3` Lux layer accepting `x`, a collection of tiles, or `(x, states)`.

# Input and Output Dimensions

- `x`: Points of shape `(points, in_channels, batches)`. The output has shape
  `(points, out_channels, batches)`.
- A tuple or vector of such arrays is taken as tiles of one mesh, which may differ in their
  numbers of points. The output is a collection of the same kind with one array per tile,
  equal to the tiles of the output for the concatenated points. Tiling bounds the size of
  the slice weights, which are the largest intermediate arrays.
- `(x, states)`, with `states` returned by [`physical_states`](@ref), evaluates the output
  at the points `x` from the cached physical states.

All samples of a batch share their numbers of points, and every point takes part in the
slices. Padding is therefore not masked.

# References

[1] Hang Zhou and Haixu Wu and Haonan Shangguan and Yuezhou Ma and Huikun Weng and Jianmin
Wang and Mingsheng Long, "Transolver-3: Scaling Up Transformer Solvers to Industrial-Scale
Geometries", doi: https://arxiv.org/abs/2602.04940

# Examples

```jldoctest
julia> model = Transolver3(3, 2; hidden_channels=16, num_layers=2, num_heads=4, num_slices=8);

julia> ps, st = Lux.setup(Xoshiro(0), model);

julia> x = rand(Float32, 50, 3, 4);

julia> size(first(model(x, ps, st)))
(50, 2, 4)

julia> tiles = (x[1:20, :, :], x[21:50, :, :]);

julia> map(size, first(model(tiles, ps, st)))
((20, 2, 4), (30, 2, 4))

julia> states = physical_states(model, tiles, ps, st);

julia> size(first(model((rand(Float32, 7, 3, 4), states), ps, st)))
(7, 2, 4)
```
"""
@concrete struct Transolver3 <: AbstractLuxContainerLayer{(:embedding, :blocks, :projection)}
    embedding
    blocks
    projection
end

function Transolver3(
        in_channels::Integer, out_channels::Integer;
        hidden_channels::Integer = 256,
        num_layers::Integer = 5,
        num_heads::Integer = 8,
        num_slices::Integer = 32,
        mlp_ratio::Integer = 1,
        activation = gelu,
    )
    in_channels > 0 ||
        throw(ArgumentError(lazy"in_channels must be positive, got $in_channels"))
    out_channels > 0 ||
        throw(ArgumentError(lazy"out_channels must be positive, got $out_channels"))
    hidden_channels > 0 ||
        throw(ArgumentError(lazy"hidden_channels must be positive, got $hidden_channels"))
    num_layers > 0 ||
        throw(ArgumentError(lazy"num_layers must be positive, got $num_layers"))
    num_heads > 0 && hidden_channels % num_heads == 0 || throw(
        ArgumentError(
            lazy"num_heads must be positive and divide hidden_channels = $hidden_channels, got $num_heads"
        )
    )
    num_slices > 0 ||
        throw(ArgumentError(lazy"num_slices must be positive, got $num_slices"))
    mlp_ratio > 0 ||
        throw(ArgumentError(lazy"mlp_ratio must be positive, got $mlp_ratio"))

    embedding_bias(rng, dims...) = rand32(rng, dims...) ./ hidden_channels
    embedding = Chain(
        transolver_dense(in_channels => 2 * hidden_channels, activation),
        transolver_dense(2 * hidden_channels => hidden_channels; init_bias = embedding_bias),
    )
    blocks = ntuple(num_layers) do _
        return TransolverBlock(hidden_channels, num_heads, num_slices, mlp_ratio, activation)
    end
    projection = Chain(
        transolver_norm(hidden_channels), transolver_dense(hidden_channels => out_channels)
    )

    return Transolver3(
        embedding,
        NamedTuple{ntuple(i -> Symbol(:layer_, i), num_layers)}(blocks),
        projection,
    )
end

const TransolverTiles = Union{
    Tuple{AbstractArray{<:Any, 3}, Vararg{AbstractArray{<:Any, 3}}},
    AbstractVector{<:AbstractArray{<:Any, 3}},
}

function embed_tile(model::Transolver3, x::AbstractArray{<:Any, 3}, ps, st)
    return first(model.embedding(permutedims(x, (2, 1, 3)), ps.embedding, st.embedding))
end

function project_tile(model::Transolver3, h, ps, st)
    y, _ = model.projection(h, ps.projection, st.projection)
    return permutedims(y, (2, 1, 3))
end

# Advances one tile through `layers`, taking the attended states from `states`.
function advance_tile(model::Transolver3, h, states, layers, ps, st)
    names = keys(model.blocks)
    for i in layers
        name = names[i]
        h = update_tile(
            model.blocks[i], h, states[:, :, :, i],
            getproperty(ps.blocks, name), getproperty(st.blocks, name),
        )
    end
    return h
end

function (model::Transolver3)(x::AbstractArray{<:Any, 3}, ps, st::NamedTuple)
    (y,), st = model((x,), ps, st)
    return y, st
end

function (model::Transolver3)(xs::TransolverTiles, ps, st::NamedTuple)
    hs = map(x -> embed_tile(model, x, ps, st), xs)
    names = keys(model.blocks)
    for i in eachindex(names)
        hs = update_tiles(
            model.blocks[i], hs,
            getproperty(ps.blocks, names[i]), getproperty(st.blocks, names[i]),
        )
    end
    return map(h -> project_tile(model, h, ps, st), hs), st
end

function update_tiles(block::TransolverBlock, hs, ps, st)
    states = block_states(block, hs, ps, st)
    return map(h -> update_tile(block, h, states, ps, st), hs)
end

function (model::Transolver3)(
        (x, states)::Tuple{<:AbstractArray{<:Any, 3}, <:AbstractArray{<:Any, 4}},
        ps, st::NamedTuple,
    )
    num_layers = length(model.blocks)
    size(states, 4) == num_layers || throw(
        ArgumentError(
            lazy"expected the physical states of $num_layers layers, got $(size(states, 4))"
        )
    )
    h = advance_tile(model, embed_tile(model, x, ps, st), states, 1:num_layers, ps, st)
    return project_tile(model, h, ps, st), st
end

"""
    physical_states(model::Transolver3, chunks, ps, st) -> states

Compute the physical states of every layer of a [`Transolver3`](@ref) for the mesh formed
by `chunks`, an iterable of arrays of shape `(points, in_channels, batches)`.

`model((x, states), ps, st)` then evaluates the output at any points `x` of the same
samples. When `x` is one of the chunks, the result equals the corresponding part of the
output of `model` for the whole mesh.

Only one chunk is processed at a time, so the memory required is that of the largest
chunk, however large the mesh is. In exchange, `chunks` is iterated once per layer, and a
chunk is advanced through all previous layers each time. `chunks` can be a generator that
loads each chunk when it is reached. A subset of the mesh that covers the geometry
uniformly gives an approximation of the physical states of the whole mesh.

The returned array has shape
`(hidden_channels, num_slices * num_heads, batches, num_layers)` and holds the states
after the attention, mapped back to the point features.
"""
function physical_states(model::Transolver3, chunks, ps, st::NamedTuple)
    first_states = layer_states(model, chunks, nothing, 1, ps, st)
    states = similar(first_states, size(first_states)..., length(model.blocks))
    states[:, :, :, 1] = first_states
    for layer in 2:length(model.blocks)
        states[:, :, :, layer] = layer_states(model, chunks, states, layer, ps, st)
    end
    return states
end

# Attended states of `layer`, from chunks advanced through the layers before it with the
# states already in `states`.
function layer_states(model::Transolver3, chunks, states, layer, ps, st)
    name = keys(model.blocks)[layer]
    block = model.blocks[layer]
    ps_block, st_block = getproperty(ps.blocks, name), getproperty(st.blocks, name)
    sums, mass = mapreduce((a, b) -> a .+ b, chunks) do x
        h = advance_tile(model, embed_tile(model, x, ps, st), states, 1:(layer - 1), ps, st)
        return tile_statistics(block, h, ps_block, st_block)
    end
    return attend_states(block.attention, sums, mass, ps_block.attention)
end
