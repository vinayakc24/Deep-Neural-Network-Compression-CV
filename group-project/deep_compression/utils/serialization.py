# saving and loading compressed models in NPZ format
# for each layer we store:
#   - mask (as sparse indices to save space)
#   - non-zero weight values (float16 to halve the size)
#   - bias
#   - quantization codebook + indices (if quantized)
#   - huffman codebook (if huffman encoded)
# then we compare against the original uncompressed model to see how much we saved

import numpy as np
import os
import torch
from ..compression.linear import CompressedLinear


def save_compressed_npz(model,filepath,quantization_info=None,
                        huffman_info=None):
    # save the compressed model to .npz file
    # only stores what we need to reconstruct the model
    save_dict={}
    layer_idx=0

    for name,module in model.named_modules():
        if isinstance(module,CompressedLinear):
            prefix=f'layer_{layer_idx}'

            weight_np=module.weight.data.cpu().numpy()
            mask_np=module.mask.data.cpu().numpy()

            # save mask as sparse indices instead of full matrix (much smaller)
            nonzero_rows,nonzero_cols=np.where(mask_np>0)
            save_dict[f'{prefix}_mask_rows']=nonzero_rows.astype(np.int16)
            save_dict[f'{prefix}_mask_cols']=nonzero_cols.astype(np.int16)
            save_dict[f'{prefix}_shape']=np.array(weight_np.shape)

            # only save the non-zero weights (pruned ones are just 0 anyway)
            nonzero_weights=weight_np[mask_np>0]
            save_dict[f'{prefix}_weights']=nonzero_weights.astype(np.float16) # float16 saves space

            # bias
            if module.bias is not None:
                save_dict[f'{prefix}_bias']=module.bias.data.cpu().numpy()

            # quantization info (centroids + which cluster each weight belongs to)
            if quantization_info and name in quantization_info:
                q_info=quantization_info[name]
                save_dict[f'{prefix}_centroids']=q_info['centroids'].astype(np.float16)
                # only save indices for non-zero positions
                indices=q_info['indices']
                nonzero_mask=mask_np.flatten()>0
                save_dict[f'{prefix}_q_indices']=indices[nonzero_mask].astype(np.uint8)

            layer_idx+=1

    save_dict['num_layers']=np.array([layer_idx])

    # save huffman info if we did huffman encoding
    if huffman_info:
        for layer_name,h_info in huffman_info.items():
            save_dict[f'huffman_{layer_name}_bits']=np.frombuffer(
                h_info['encoded_bits'].encode('ascii'),dtype=np.uint8)
            # save codebook as arrays of ascii values
            for symbol,code in h_info['codebook'].items():
                save_dict[f'huffman_{layer_name}_code_{symbol}']=\
                    np.array([ord(c) for c in code],dtype=np.uint8)

    np.savez_compressed(filepath,**save_dict)

    file_size=os.path.getsize(filepath)
    print(f"\nCompressed model saved to: {filepath}")
    print(f"  File size: {file_size:,} bytes ({file_size/1024:.1f} KB)")

    return file_size


def save_original_npz(model,filepath):
    # save the original uncompressed model for size comparison
    save_dict={}
    layer_idx=0

    for name,module in model.named_modules():
        if hasattr(module,'weight') and isinstance(module.weight,torch.nn.Parameter):
            prefix=f'layer_{layer_idx}'
            save_dict[f'{prefix}_weight']=module.weight.data.cpu().numpy()
            if hasattr(module,'bias') and module.bias is not None:
                save_dict[f'{prefix}_bias']=module.bias.data.cpu().numpy()
            layer_idx+=1

    np.savez(filepath,**save_dict)

    file_size=os.path.getsize(filepath)
    print(f"\nOriginal model saved to: {filepath}")
    print(f"  File size: {file_size:,} bytes ({file_size/1024:.1f} KB)")

    return file_size


def load_compressed_npz(filepath):
    # load a compressed model back from .npz file
    # reconstructs the weights, masks, quantization info etc.
    data=np.load(filepath,allow_pickle=True)
    num_layers=data['num_layers'][0]

    model_data={}
    for i in range(num_layers):
        prefix=f'layer_{i}'
        layer_data={}

        shape=data[f'{prefix}_shape']
        layer_data['shape']=tuple(shape)

        # reconstruct the mask from sparse indices
        mask=np.zeros(shape,dtype=np.float32)
        rows=data[f'{prefix}_mask_rows']
        cols=data[f'{prefix}_mask_cols']
        mask[rows,cols]=1.0
        layer_data['mask']=mask

        # reconstruct weights (fill in non-zero positions)
        weights=np.zeros(shape,dtype=np.float32)
        nonzero_vals=data[f'{prefix}_weights'].astype(np.float32)
        weights[rows,cols]=nonzero_vals
        layer_data['weights']=weights

        # bias
        bias_key=f'{prefix}_bias'
        if bias_key in data:
            layer_data['bias']=data[bias_key]

        # quantization info
        centroids_key=f'{prefix}_centroids'
        if centroids_key in data:
            layer_data['centroids']=data[centroids_key].astype(np.float32)
            indices_key=f'{prefix}_q_indices'
            if indices_key in data:
                layer_data['q_indices']=data[indices_key]

        model_data[f'layer_{i}']=layer_data

    return model_data
