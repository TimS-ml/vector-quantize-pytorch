"""Public API for vector-quantize-pytorch.

Re-exports every quantizer family so users can `from vector_quantize_pytorch
import VectorQuantize, FSQ, ...`. This file is exports-only: no logic lives here.
"""

# core VQ + residual / grouped VQ variants
from vector_quantize_pytorch.vector_quantize_pytorch import VectorQuantize
from vector_quantize_pytorch.residual_vq import ResidualVQ, GroupedResidualVQ
# random-projection quantizer (BEST-RQ) and the scalar/lookup-free families
from vector_quantize_pytorch.random_projection_quantizer import RandomProjectionQuantizer
from vector_quantize_pytorch.finite_scalar_quantization import FSQ
from vector_quantize_pytorch.lookup_free_quantization import LFQ
from vector_quantize_pytorch.residual_lfq import ResidualLFQ, GroupedResidualLFQ
from vector_quantize_pytorch.residual_fsq import ResidualFSQ, GroupedResidualFSQ
from vector_quantize_pytorch.latent_quantization import LatentQuantize

# similarity-based VQ (SimVQ) and its residual variant
from vector_quantize_pytorch.sim_vq import SimVQ
from vector_quantize_pytorch.residual_sim_vq import ResidualSimVQ

# binary latent mapper and multi-scale hierarchical VQ
from vector_quantize_pytorch.binary_mapper import BinaryMapper
from vector_quantize_pytorch.hierarchical_vq import HierarchicalVQ

# Sequential helper that routes a single quantizer's multi-output through a stack
from vector_quantize_pytorch.utils import Sequential
