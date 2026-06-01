"""utils.Sequential — a Sequential container that knows about quantizers.

Vanilla `nn.Sequential` assumes every module returns a single tensor. The
quantizers in this library instead return a *tuple* — e.g. ``(quantized,
indices, commit_loss)``. This custom :class:`Sequential` lets you interleave
ordinary modules (encoders, projections, activations) with exactly one
quantizer: ordinary modules consume/return a plain tensor, while the quantizer's
first output is threaded forward as ``x`` and its remaining outputs (``*rest``,
e.g. indices + loss) are captured and appended to the final return value.
"""

import torch
from torch import nn
from torch.nn import Module, ModuleList

# quantization

from vector_quantize_pytorch.vector_quantize_pytorch import VectorQuantize
from vector_quantize_pytorch.residual_vq import ResidualVQ, GroupedResidualVQ
from vector_quantize_pytorch.random_projection_quantizer import RandomProjectionQuantizer
from vector_quantize_pytorch.finite_scalar_quantization import FSQ
from vector_quantize_pytorch.lookup_free_quantization import LFQ
from vector_quantize_pytorch.residual_lfq import ResidualLFQ, GroupedResidualLFQ
from vector_quantize_pytorch.residual_fsq import ResidualFSQ, GroupedResidualFSQ
from vector_quantize_pytorch.latent_quantization import LatentQuantize
from vector_quantize_pytorch.sim_vq import SimVQ
from vector_quantize_pytorch.residual_sim_vq import ResidualSimVQ
from vector_quantize_pytorch.hierarchical_vq import HierarchicalVQ

# registry of all quantizer types. Sequential uses this to detect which member
# of the stack is "the quantizer" (and to assert there is exactly one).
QUANTIZE_KLASSES = (
    VectorQuantize,
    ResidualVQ,
    GroupedResidualVQ,
    RandomProjectionQuantizer,
    FSQ,
    LFQ,
    SimVQ,
    ResidualSimVQ,
    ResidualLFQ,
    GroupedResidualLFQ,
    ResidualFSQ,
    GroupedResidualFSQ,
    LatentQuantize,
    HierarchicalVQ
)

# ===================================
# Sequential
# ===================================

class Sequential(Module):
    """A Sequential stack containing exactly one quantizer.

    Idea: most modules map ``tensor -> tensor``; a quantizer maps
    ``tensor -> (quantized, *rest)`` where ``*rest`` is typically
    ``(indices, commit_loss)``. This container runs the modules in order,
    feeding the quantizer's first output forward as the running ``x`` and
    remembering the quantizer's extra outputs so they can be returned alongside
    the final tensor.

    Args:
        *fns: the ordered modules. Exactly one must be a quantizer (an instance
            of :data:`QUANTIZE_KLASSES`); enforced by an assert in ``__init__``.

    Returns (from forward): ``(x, *rest)`` where ``x`` is the final tensor and
    ``*rest`` are the quantizer's auxiliary outputs (e.g. indices, loss).
    """

    def __init__(
        self,
        *fns: Module
    ):
        super().__init__()
        # exactly-one-quantizer invariant: ``rest`` below is only well-defined if
        # precisely one module in the stack emits the quantizer tuple.
        assert sum([int(isinstance(fn, QUANTIZE_KLASSES)) for fn in fns]) == 1, 'this special Sequential must contain exactly one quantizer'

        self.fns = ModuleList(fns)

    def forward(
        self,
        x,
        **kwargs
    ):
        """Run the stack, routing the quantizer's multi-output.

        Flow:
        1. iterate modules in order.
        2. non-quantizer modules: ``x = fn(x)`` (plain tensor passthrough).
        3. the quantizer: ``x, *rest = fn(x, **kwargs)`` — first output becomes
           the new ``x``, the rest (indices/loss) is stashed in ``rest``.
        4. return ``(x, *rest)`` so callers receive the final tensor plus the
           quantizer's auxiliary outputs. ``**kwargs`` is forwarded only to the
           quantizer.
        """
        for fn in self.fns:

            # plain module: single-tensor in/out, keep threading x
            if not isinstance(fn, QUANTIZE_KLASSES):
                x = fn(x)
                continue

            # the one quantizer: split its tuple output into x (first) and rest
            x, *rest = fn(x, **kwargs)

        # re-attach the quantizer's auxiliary outputs to the final tensor
        output = (x, *rest)

        return output
