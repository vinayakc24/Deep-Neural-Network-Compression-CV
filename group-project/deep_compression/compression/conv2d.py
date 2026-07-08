# compressed conv2d layer with pruning and quantization support
# same idea as CompressedLinear but for convolutional layers
# extends nn.Conv2d and adds:
#   - pruning: zero out weights below a magnitude threshold using a binary mask
#   - quantization: cluster weights into k clusters using k-means (sklearn, runs on cpu)
#     stores a cluster_map (uint8, O(n) size) and a centroids array (float32, O(k) size)
#   - forward pass has 3 modes: normal, prune, quantize

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans


class CompressedConv2d(nn.Conv2d):
    # conv2d layer that supports pruning masks and weight quantization
    # mask is all 1s initially (nothing pruned), mode starts as 'normal'
    def __init__(self,in_channels,out_channels,kernel_size,
                 stride=1,padding=0,dilation=1,groups=1,
                 bias=True,padding_mode='zeros',device=None,dtype=None):
        super().__init__(in_channels,out_channels,kernel_size,
                         stride,padding,dilation,groups,
                         bias,padding_mode,device,dtype)

        # mask starts as all ones = nothing pruned yet (same shape as weight)
        self.register_buffer('mask',torch.ones_like(self.weight))

        # quantization stuff - populated when quantize() is called
        self.cluster_map=None   # uint8 tensor, same shape as weight flattened, stores cluster index
        self.centroids=None     # float32 array of size k, the actual centroid values

        self.mode='normal'  # can be 'normal', 'prune', or 'quantize'

    def prune(self,threshold):
        # zero out weights whose absolute value is below threshold
        # updates the mask: mask[i]=0 if |weight[i]| < threshold
        # once pruned, those weights stay zero during forward pass
        new_mask=(self.weight.data.abs()>=threshold).float()
        # combine with existing mask so we dont accidentally un-prune anything
        self.mask.data=self.mask.data*new_mask
        # actually zero out the pruned weights
        self.weight.data*=self.mask.data

        total=self.mask.numel()
        pruned=(self.mask==0).sum().item()
        print(f"  Pruned {pruned}/{total} weights ({100*pruned/total:.1f}% sparse)")

    def quantize(self,k):
        # cluster the weights into k clusters using k-means
        # after this we have:
        #   - cluster_map: O(n) uint8 tensor storing which cluster each weight belongs to
        #   - centroids: O(k) float32 array with the actual centroid values
        # note: sklearn is a CPU library so we move weights to cpu first

        weight_np=self.weight.data.cpu().numpy().flatten()
        mask_np=self.mask.data.cpu().numpy().flatten()

        # only cluster the non-zero (surviving) weights
        nonzero_idx=np.where(mask_np>0)[0]
        nonzero_weights=weight_np[nonzero_idx]

        if len(nonzero_weights)==0:
            # everything was pruned, nothing to quantize
            print("  All weights pruned, skipping quantization")
            return

        # dont ask for more clusters than we have unique values
        num_unique=len(np.unique(nonzero_weights))
        actual_k=min(k,num_unique)

        # k-means clustering (reshape to column vector like flat_M in assignment 5)
        kmeans=KMeans(n_clusters=actual_k,n_init=10,random_state=42,max_iter=300)
        kmeans.fit(nonzero_weights.reshape(-1,1))

        centroids=kmeans.cluster_centers_.flatten()  # shape (k,) float64
        labels=kmeans.labels_                        # shape (n_nonzero,) int

        # build cluster map for ALL weights (pruned ones get index 0, doesnt matter)
        cluster_map=np.zeros(len(weight_np),dtype=np.uint8)
        quantized_weights=np.zeros_like(weight_np)

        for i,idx in enumerate(nonzero_idx):
            cluster_map[idx]=labels[i]
            quantized_weights[idx]=centroids[labels[i]]  # replace weight with centroid

        # store quantization info
        self.cluster_map=torch.tensor(cluster_map,dtype=torch.uint8)
        self.centroids=centroids.astype(np.float32)

        # update the actual weights with quantized values
        self.weight.data=torch.tensor(
            quantized_weights.reshape(self.weight.shape),
            dtype=torch.float32).to(self.weight.device)

        print(f"  Quantized into {actual_k} clusters")
        print(f"    Centroids: {centroids[:8]}{'...' if len(centroids)>8 else ''}")

    def forward(self,x):
        if self.mode=='normal':
            # standard conv2d forward pass, no compression applied
            return F.conv2d(x,self.weight,self.bias,self.stride,
                           self.padding,self.dilation,self.groups)

        elif self.mode=='prune':
            # apply mask to zero out pruned weights during forward
            masked_weight=self.weight*self.mask
            return F.conv2d(x,masked_weight,self.bias,self.stride,
                           self.padding,self.dilation,self.groups)

        elif self.mode=='quantize':
            # use quantized weights (already stored in self.weight after quantize() call)
            # mask is still applied to keep pruned weights at zero
            masked_weight=self.weight*self.mask
            return F.conv2d(x,masked_weight,self.bias,self.stride,
                           self.padding,self.dilation,self.groups)

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def get_sparsity(self):
        # what fraction of weights are pruned (zeroed out)
        total=self.mask.numel()
        pruned=(self.mask==0).sum().item()
        return pruned/total

    def extra_repr(self):
        return (f'{self.in_channels}, {self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, '
                f'mode={self.mode}, sparsity={self.get_sparsity():.2%}')


def replace_conv2d_with_compressed(model):
    # swap all nn.Conv2d layers for CompressedConv2d
    # copies over trained weights so nothing is lost
    for name,module in model.named_children():
        if isinstance(module,nn.Conv2d) and not isinstance(module,CompressedConv2d):
            compressed=CompressedConv2d(
                module.in_channels,module.out_channels,
                module.kernel_size,stride=module.stride,
                padding=module.padding,dilation=module.dilation,
                groups=module.groups,bias=(module.bias is not None),
                padding_mode=module.padding_mode)
            compressed.weight.data=module.weight.data.clone()
            if module.bias is not None:
                compressed.bias.data=module.bias.data.clone()
            setattr(model,name,compressed)
        elif len(list(module.children()))>0:
            # recurse into submodules (for nested models like ResNet)
            replace_conv2d_with_compressed(module)

    print("Replaced nn.Conv2d layers with CompressedConv2d (mask+quantize enabled)")
    return model
