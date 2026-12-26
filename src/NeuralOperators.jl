module NeuralOperators

using AbstractFFTs: fft, rfft, ifft, irfft, fftshift
using Base.Broadcast: BroadcastFunction
using ConcreteStructs: @concrete
import FFTW
using LinearAlgebra: Diagonal, Hermitian, I, Symmetric, UpperTriangular, cholesky, diag, eigen!,
    pinv, qr, svd
using Random: Random, AbstractRNG

using Lux: Lux, Chain, Dense, Conv, Parallel, NoOpLayer, WrappedFunction, Scale, LayerNorm, recursive_eltype
using LuxCore: LuxCore, AbstractLuxLayer, AbstractLuxWrapperLayer, AbstractLuxContainerLayer
using LuxLib: fast_activation!!
using NNlib: batched_mul, gelu, relu, pad_constant, scaled_dot_product_attention, sigmoid,
    sigmoid_fast, softmax, tanh_fast
using PrecompileTools: @compile_workload, @setup_workload
using SciMLPublic: @public
using WeightInitializers: glorot_uniform, rand32, truncated_normal, zeros32

include("utils.jl")

include("transform.jl")
include("laplace_beltrami.jl")
include("layers.jl")

include("models/fno.jl")
include("models/deeponet.jl")
include("models/nomad.jl")
include("models/afno.jl")
include("models/norm.jl")
include("models/transolver3.jl")
include("precompilation.jl")

export FourierTransform, LaplaceBeltramiTransform
export laplace_beltrami_basis
export SpectralConv, OperatorConv, SpectralKernel, OperatorKernel
export GridEmbedding, ComplexDecomposedLayer, SoftGating

export FourierNeuralOperator
export DeepONet
export NOMAD
export AdaptiveFourierNeuralOperator
export NORM
export Transolver3, physical_states

@public AbstractTransform, transform, truncate_modes, inverse

end
