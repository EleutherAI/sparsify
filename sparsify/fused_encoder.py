from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F


class EncoderOutput(NamedTuple):
    top_acts: torch.Tensor
    """Activations of the top-k latents."""

    top_indices: torch.Tensor
    """Indices of the top-k features."""

    pre_acts: torch.Tensor
    """Activations before the top-k selection."""


# Number of rows processed at a time in the dense part of the backward pass
PREACTS_GRAD_BLOCK = 1024


class FusedEncoder(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, input, weight, bias, k: int, activation: Literal["groupmax", "topk"]
    ):
        """
        input:  (N, D)
        weight: (M, D)
        bias:   (M,)
        k:      int (number of top elements to select along dim=1)
        """
        preacts = F.relu(F.linear(input, weight, bias))

        # Get top-k values and indices for each row
        if activation == "topk":
            values, indices = torch.topk(preacts, k, dim=-1, sorted=False)
        elif activation == "groupmax":
            values, indices = preacts.unflatten(-1, (k, -1)).max(dim=-1)

            # torch.max gives us indices into each group, but we want indices into the
            # flattened tensor. Add the offsets to get the correct indices.
            num_latents = preacts.shape[1]
            offsets = torch.arange(
                0, num_latents, num_latents // k, device=preacts.device
            )
            indices = offsets + indices
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Save tensors needed for the backward pass
        ctx.save_for_backward(input, weight, bias, indices, values)
        ctx.k = k

        # Most steps only backpropagate through `values`. Don't allocate a dense
        # (N, M) tensor of zeros for the gradient of `preacts` when it is unused.
        ctx.set_materialize_grads(False)
        return values, indices, preacts

    @staticmethod
    def backward(ctx, grad_values, grad_indices, grad_preacts):
        input, weight, bias, indices, values = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None

        if grad_values is None:
            grad_values = torch.zeros_like(values)

        # The ReLU passes no gradient to a selected latent whose pre-activation
        # was clipped to zero.
        grad_values = grad_values * (values > 0)

        # --- Grad w.r.t. input ---
        if ctx.needs_input_grad[0]:
            grad_input = F.embedding_bag(
                indices,
                weight,
                mode="sum",
                per_sample_weights=grad_values.type_as(weight),
            )

        # --- Grad w.r.t. weight ---
        if ctx.needs_input_grad[1]:
            grad_weight = torch.zeros_like(weight)
            # Compute contributions from each top-k element:
            # computed as grad_values * input for each top-k location.
            contributions = grad_values.unsqueeze(2) * input.unsqueeze(1)
            _, _, D = contributions.shape
            # Flatten contributions to shape (N*k, D)
            contributions = contributions.reshape(-1, D)

            # Accumulate contributions into the correct rows of grad_weight.
            grad_weight.index_add_(0, indices.flatten(), contributions.type_as(weight))

        # --- Grad w.r.t. bias ---
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = torch.zeros_like(bias)
            grad_bias.index_add_(
                0, indices.flatten(), grad_values.flatten().type_as(bias)
            )

        # Losses computed from `preacts` (AuxK, Multi-TopK) select their latents
        # outside of this function, so their gradient arrives as a dense (N, M)
        # tensor. Walk the batch in blocks to bound the float32 temporary.
        if grad_preacts is not None:
            # `preacts` is not saved, since that would keep an (N, M) tensor alive
            # on every step. Recompute its sign in the dtype of the forward pass.
            fwd_weight = weight.type_as(grad_preacts)
            fwd_bias = None if bias is None else bias.type_as(grad_preacts)

            for start in range(0, len(input), PREACTS_GRAD_BLOCK):
                rows = slice(start, start + PREACTS_GRAD_BLOCK)
                x = input[rows]
                active = F.linear(x.type_as(grad_preacts), fwd_weight, fwd_bias) > 0
                grad = (grad_preacts[rows] * active).type_as(weight)

                if grad_input is not None:
                    grad_input[rows] += grad @ weight
                if grad_weight is not None:
                    grad_weight.addmm_(grad.mT, x.type_as(weight))
                if grad_bias is not None:
                    grad_bias += grad.sum(0).type_as(bias)

        # The k parameter is an int, so return None for its gradient.
        return grad_input, grad_weight, grad_bias, None, None


def fused_encoder(
    input,
    weight,
    bias,
    k: int,
    activation: Literal["groupmax", "topk"],
) -> EncoderOutput:
    """
    Convenience wrapper that performs an nn.Linear followed by `activation` with
    a backward pass optimized using index_add.
    """
    return EncoderOutput(
        *FusedEncoder.apply(input, weight, bias, k, activation)  # type: ignore
    )
