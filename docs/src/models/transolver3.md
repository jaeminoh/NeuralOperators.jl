# Transolver-3

Transolver-3 is a transformer for operator learning on unstructured meshes. Like its
predecessors, it does not let the mesh points attend to each other. It groups them into a
small number of learned *slices*, and applies attention among the *physical states* of
the slices. Transolver-3 arranges this computation so that a mesh never has to be
processed as a whole, which scales it to meshes with more than a hundred million cells.

## Physics-Attention

A block first assigns every point $i$ with features $x_i$ to $M$ slices by the weights

```math
w_i = \operatorname{softmax}\left(\frac{\operatorname{Linear}_2(x_i)}{\tau}\right)
\in \mathbb{R}^{M}
```

with a learned temperature $\tau$. The physical state of slice $j$ is the weighted average
of the projected features of its points,

```math
s_j = \frac{\sum_{i} w_{ij} \operatorname{Linear}_1(x_i)}{\sum_{i} w_{ij}}
```

Self-attention among the $M$ states gives the updated states $s'_j$, which are distributed
back to the points with the same weights:

```math
x^{\text{out}}_i = \operatorname{Linear}_3\Bigl(\sum_{j} w_{ij} \, s'_j\Bigr)
```

With several heads, each head has its own slices, states and linear maps, and the outputs
of the heads are added. The attention acts on $M$ tokens, whatever the number of points
$N$ is.

## Faster slice and deslice

Since $\operatorname{Linear}_1$ and $\operatorname{Linear}_3$ are linear, they commute with
the sums over points and over slices. Transolver-3 applies them to the $M$ states instead
of to the $N$ points:

```math
s_j = \frac{\operatorname{Linear}_1\bigl(\sum_{i} w_{ij} \, x_i\bigr)}{\sum_{i} w_{ij}},
\qquad
x^{\text{out}}_i = \sum_{j} w_{ij} \operatorname{Linear}_3(s'_j)
```

The bias of $\operatorname{Linear}_1$ is multiplied by $\sum_i w_{ij}$ so that the result is
unchanged, and that of $\operatorname{Linear}_3$ is added after the sum. The projected
features of the points are never formed.

## Tiling and decoupled inference

In this form, a point enters the states only through the two sums $\sum_i w_{ij} x_i$ and
$\sum_i w_{ij}$, and it leaves the block as a function of its own features and the states
$\operatorname{Linear}_3(s'_j)$. Both sums can be accumulated over parts of the mesh, which
is used in two ways.

- **Tiling.** A mesh passed as a collection of tiles is processed tile by tile within
  each block. The $N \times M$ slice weights, the largest intermediate arrays, then exist
  for one tile at a time. The result equals that for the concatenated points.
- **Decoupled inference.** [`physical_states`](@ref) computes
  $\operatorname{Linear}_3(s'_j)$ for every layer from chunks of the mesh, holding the
  features of only one chunk in memory. Given these states, the output at any set of
  points is computed independently of all other points.

## Usage

Points have the shape `(points, channels, batch)`. The channels are usually the
coordinates of a point concatenated with further inputs, such as surface normals or the
values of an input function.

```@example transolver3
using NeuralOperators, Lux, Random

rng = Xoshiro(0)

model = Transolver3(
    6, 4;
    hidden_channels = 64,
    num_layers = 4,
    num_heads = 4,
    num_slices = 16,
    mlp_ratio = 2,
)

ps, st = Lux.setup(rng, model)

x = rand(rng, Float32, 1000, 6, 2)  # 1000 points: coordinates and normals

u, st = model(x, ps, st)

size(u)
```

A tuple or a vector of arrays is taken as the tiles of one mesh. The output has one array
per tile:

```@example transolver3
tiles = (x[1:300, :, :], x[301:700, :, :], x[701:1000, :, :])

us, st = model(tiles, ps, st)

vcat(us...) ≈ u
```

For a mesh that is too large to be evaluated at once, the physical states are computed
first and then decoded chunk by chunk. `physical_states` accepts any iterable, so the
chunks can be loaded one at a time:

```@example transolver3
chunks = (x[range, :, :] for range in (1:300, 301:700, 701:1000))

states = physical_states(model, chunks, ps, st)

u_chunk, st = model((x[301:700, :, :], states), ps, st)

u_chunk ≈ u[301:700, :, :]
```

The states can also be decoded at points that were not used to compute them:

```@example transolver3
queries = rand(rng, Float32, 50, 6, 2)

size(first(model((queries, states), ps, st)))
```

Chunks that each cover the geometry uniformly, such as every $K$-th cell of the mesh, let
a few of them stand in for the whole mesh when the states are computed. Training on such
random subsets of large meshes is the *geometry amortized training* of the paper, and
needs no support from the model beyond accepting any number of points.

!!! note "Scope"

    - **No padding masks.** All samples of a batch share their numbers of points, and
      every point takes part in the slices. Meshes of different sizes need separate
      batches.
    - **Activation.** The default `gelu` is the `tanh` form used throughout this package.
      The reference implementation uses the exact form, available as `NNlib.gelu_erf`.
    - **Cost of the physical states.** [`physical_states`](@ref) iterates the chunks once
      per layer and advances each chunk through all previous layers every time, so its
      time grows with the square of the number of layers. This is what keeps its memory
      independent of the size of the mesh.

See [`Transolver3`](@ref) for the complete constructor documentation.

## Differences from the reference implementation

This layer computes the same function as the implementation released with the paper,
with the following differences.

- **One code path.** The reference evaluates a single array and a list of chunks with
  two formulas that differ in where the constant $10^{-5}$ enters the normalization of
  the states. Its training and evaluation scripts use the list form, which is the one
  implemented here, so an array and its tiles give the same output.
- **Cached states.** The reference caches the states $s_j$ before the attention and
  repeats the attention and $\operatorname{Linear}_3$ for every decoded chunk. This layer
  caches $\operatorname{Linear}_3(s'_j)$, so that decoding repeats neither.
- **Embedding offset.** The reference adds a learned vector to the embedded points. It is
  merged into the bias of the embedding, which is initialized as that vector is.
- **No dropout.** The reference has a dropout rate, which its configurations leave at
  zero.
- **No gradient checkpointing.** The reference recomputes the activations of each tile
  during the backward pass to save memory in training. Tiling here bounds the size of the
  slice weights, but the point features of all tiles are kept for the backward pass.
- **Unified position embedding.** The `unified_pos` and `ref` options of the reference
  only change the number of input channels, and are covered by `in_channels`.

## References

- Zhou et al., *Transolver-3: Scaling Up Transformer Solvers to Industrial-Scale
  Geometries*. [arXiv:2602.04940](https://arxiv.org/abs/2602.04940).
- Reference implementation: [thuml/Transolver-3](https://github.com/thuml/Transolver-3).
