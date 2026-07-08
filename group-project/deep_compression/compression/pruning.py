# magnitude-based weight pruning
# the idea is simple: small weights dont contribute much to the output, so we can zero them out
# steps:
#   1. compute |w| for every weight in the model
#   2. sort all weights globally by magnitude
#   3. zero out the smallest fraction (the sparsity %) using a binary mask
#   4. fine-tune the surviving weights to recover accuracy
# this is from the deep compression paper (Han et al., 2016)

import torch
import numpy as np
from .linear import CompressedLinear


def create_mask(weight_tensor,threshold):
    # mask[i,j] = 1 if |weight[i,j]| >= threshold, 0 otherwise
    # basically keeping weights that are big enough and zeroing out tiny ones
    mask=(weight_tensor.abs()>=threshold).float()
    return mask


def compute_threshold_for_sparsity(weight_tensor,target_sparsity):
    # if we want to prune 60% of weights, the threshold is the 60th percentile of |weights|
    # so we sort all magnitudes and pick the cutoff point
    magnitudes=weight_tensor.abs().flatten()
    sorted_mags,_=torch.sort(magnitudes)
    cutoff_index=int(target_sparsity*len(sorted_mags))
    cutoff_index=min(cutoff_index,len(sorted_mags)-1) # clamping just in case
    threshold=sorted_mags[cutoff_index].item()
    return threshold


def apply_pruning(model,target_sparsity=0.6):
    # apply magnitude-based pruning to all CompressedLinear layers
    # using global pruning: all weights across all layers are pooled together
    # and the globally smallest are pruned (this tends to work better than per-layer)
    print(f"\n--- Applying Pruning (target sparsity: {target_sparsity:.0%}) ---")

    # first collect all weight magnitudes across every layer
    all_magnitudes=[]
    compressed_layers=[]

    for name,module in model.named_modules():
        if isinstance(module,CompressedLinear):
            compressed_layers.append((name,module))
            # only looking at currently active weights (not already pruned)
            active_weights=module.weight.data*module.mask
            all_magnitudes.append(active_weights.abs().flatten())

    if not compressed_layers:
        print("  No CompressedLinear layers found. Run replace_linear first.")
        return model

    # find the global threshold
    all_mags=torch.cat(all_magnitudes)
    threshold=compute_threshold_for_sparsity(all_mags,target_sparsity)
    print(f"  Global magnitude threshold: {threshold:.6f}")

    # now apply masks to each layer
    total_params=0
    total_pruned=0

    for name,module in compressed_layers:
        active_weights=module.weight.data*module.mask
        new_mask=create_mask(active_weights,threshold)
        # combine with existing mask so we dont accidentally un-prune anything
        combined_mask=module.mask*new_mask
        module.set_mask(combined_mask)

        layer_total=module.weight.numel()
        layer_pruned=(combined_mask==0).sum().item()
        total_params+=layer_total
        total_pruned+=layer_pruned

        print(f"  Layer '{name}': "
              f"{layer_pruned}/{layer_total} pruned "
              f"({100*layer_pruned/layer_total:.1f}%)")

    overall_sparsity=total_pruned/total_params
    print(f"\n  Overall sparsity: {overall_sparsity:.2%}")
    print(f"  Active parameters: {total_params-total_pruned:,} "
          f"out of {total_params:,}")

    return model


def compute_sparsity(model):
    # just reports the sparsity for each CompressedLinear layer
    sparsity_dict={}
    for name,module in model.named_modules():
        if isinstance(module,CompressedLinear):
            sparsity=module.get_sparsity()
            sparsity_dict[name]=sparsity

    return sparsity_dict
