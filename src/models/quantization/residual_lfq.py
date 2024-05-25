from functools import partial
from math import ceil, log2
import random
from einops import pack, rearrange, reduce, unpack
from einx import get_at
import rootutils
import torch
import torch.nn as nn
import torch.nn.functional as F

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.quantization.lfq import LFQ, CosineSimLinear, exists


def round_up_multiple(num, mult):
    return ceil(num / mult) * mult

class ResidualLFQ(nn.Module):
    def __init__(
            self, 
            dim,
            num_quantizers,
            codebook_size,
            quantize_dropout = False,
            quantize_dropout_cutoff_index = 0,
            quantize_dropout_multiple_of = 1,
            soft_clamp_input_value = None,
            cosine_sim_project_in = False,
            codebook_scale = 1.,
            projection_has_bias = True,
            **kwargs
        ) -> None:
        super().__init__()

        codebook_dim = int(log2(codebook_size))
        requires_projection = codebook_dim != dim

        if cosine_sim_project_in:
            project_in_klass = partial(CosineSimLinear, scale = codebook_scale)
        else:
            project_in_klass = partial(nn.Linear, bias = projection_has_bias)

        self.project_in = project_in_klass(dim, codebook_dim) if requires_projection else nn.Identity()
        self.project_out = nn.Sequential(
            nn.Linear(codebook_dim, dim, bias = projection_has_bias),
            nn.LeakyReLU(),
            nn.Linear(dim, dim, bias = projection_has_bias),
        )       
        self.requires_projection = requires_projection
        self.num_quantizers = num_quantizers

        self.layers = nn.ModuleList([])
        for ind in range(num_quantizers):
            codebook_scale = 2 ** -ind
            
            ind_scale = int(ind/2) if num_quantizers == 8 else ind
            dim_scale = codebook_dim / (2**ind_scale)

            lfq = LFQ(
                dim = codebook_dim,
                codebook_scale = codebook_scale,
                soft_clamp_input_value = soft_clamp_input_value,
                codebook_size=2**dim_scale,
                **kwargs
            )

            self.layers.append(lfq)

            if exists(soft_clamp_input_value):
                soft_clamp_input_value *= 0.5

        assert all([not lfq.has_projections for lfq in self.layers])
        
        self.quantize_dropout = quantize_dropout and num_quantizers > 1

        assert quantize_dropout_cutoff_index >= 0

        self.quantize_dropout_cutoff_index = quantize_dropout_cutoff_index
        self.quantize_dropout_multiple_of = quantize_dropout_multiple_of 

    @property
    def codebooks(self):
        codebooks = [layer.codebook for layer in self.layers]
        codebooks = torch.stack(codebooks, dim = 0)
        return codebooks
    
    def get_codes_from_indices(self, indices):

        batch, quantize_dim = indices.shape[0], indices.shape[-1]

        # may also receive indices in the shape of 'b h w q' (accept_image_fmap)

        indices, ps = pack([indices], 'b * q')

        # because of quantize dropout, one can pass in indices that are coarse
        # and the network should be able to reconstruct

        if quantize_dim < self.num_quantizers:
            assert self.quantize_dropout > 0., 'quantize dropout must be greater than 0 if you wish to reconstruct from a signal with less fine quantizations'
            indices = F.pad(indices, (0, self.num_quantizers - quantize_dim), value = -1)

        # take care of quantizer dropout

        mask = indices == -1.
        indices = indices.masked_fill(mask, 0) # have it fetch a dummy code to be masked out later

        all_codes = get_at('q [c] d, b n q -> q b n d', self.codebooks, indices)

        # mask out any codes that were dropout-ed

        all_codes = all_codes.masked_fill(rearrange(mask, 'b n q -> q b n 1'), 0.)

        # if (accept_image_fmap = True) then return shape (quantize, batch, height, width, dimension)

        all_codes, = unpack(all_codes, ps, 'q b * d')

        return all_codes

    def get_output_from_indices(self, indices):
        codes = self.get_codes_from_indices(indices)
        codes_summed = reduce(codes, 'q ... -> ...', 'sum')
        return self.project_out(codes_summed)
    
    def forward(self, x:torch.Tensor):
        num_quant, quant_dropout_multiple_of, device = self.num_quantizers, self.quantize_dropout_multiple_of, x.device
        
        feat_in = x
       
        x = self.project_in(x)
        quantized_out = 0.
        residual = x

        all_losses = []
        all_indices = []

        if self.quantize_dropout:
            rand_quantize_dropout_index = random.randrange(self.quantize_dropout_cutoff_index, num_quant)

            if quant_dropout_multiple_of != 1:
                rand_quantize_dropout_index = round_up_multiple(rand_quantize_dropout_index + 1, quant_dropout_multiple_of) - 1
            

            null_indices = torch.full(x.shape[:2], -1., device = device, dtype = torch.long)
            null_loss = torch.tensor(0., device = device, dtype = x.dtype)

        for quantizer_index, layer in enumerate(self.layers):
            if self.quantize_dropout and quantizer_index > rand_quantize_dropout_index:
                all_indices.append(null_indices)
                all_losses.append(null_loss)
                continue

            quantized, indices, loss = layer(residual)

            residual = residual - quantized
            quantized_out = quantized_out + quantized

            all_indices.append(indices)
            all_losses.append(loss)
        
        feat_out = self.project_out(quantized_out)

        all_losses, all_indices = map(partial(torch.stack, dim = -1), (all_losses, all_indices))

        if self.requires_projection:
            loss = torch.mean(all_losses) + 0.1*(F.mse_loss(feat_in, feat_out, reduction="none").mean())
        else:
            loss = torch.mean(all_losses)

        return feat_out, all_indices, loss
    

class GroupedResidualLFQ(nn.Module):
    def __init__(
            self,
            dim,
            codebook_size,
            groups = 1,
            **kwargs
        ) -> None:
        super().__init__()

        self.dim = dim
        self.groups = groups
        assert (self.dim % self.groups) == 0

        dim_per_group = self.dim // self.groups

        self.rvqs = nn.ModuleList([])

        for _ in range(groups):
            self.rvqs.append(ResidualLFQ(
                dim = dim_per_group,
                codebook_size = codebook_size,
                **kwargs
            ))

    @property
    def codebooks(self):
        return torch.stack(tuple(rvq.codebooks for rvq in self.rvqs))
    
    def get_codes_from_indices(self, indices):
        codes = tuple(rvq.get_codes_from_indices(chunk_indices) for rvq, chunk_indices in zip(self.rvqs, indices))
        return torch.stack(codes)
    
    def get_output_from_indices(self, indices):
        outputs = tuple(rvq.get_output_from_indices(chunk_indices) for rvq, chunk_indices in zip(self.rvqs, indices))
        return torch.cat(outputs, dim = self.split_dim)
    
    def forward(self, x:torch.Tensor):
        assert x.shape[-1] == self.dim,  f"Assertion failed: x.shape[-1] = {x.shape[-1]}, self.dim = {self.dim}"

        x = x.chunk(self.groups, dim = -1)

        out = tuple(rvq(chunk) for rvq, chunk in zip(self.rvqs, x))
        out = tuple(zip(*out))        

        quantized, all_indices, commit_losses = out

        quantized = torch.cat(quantized, dim = -1)
        all_indices = torch.stack(all_indices)
        commit_losses = torch.stack(commit_losses)

        return quantized, all_indices, torch.sum(commit_losses)


if __name__ == "__main__":
    quantizer = ResidualLFQ(dim = 128, codebook_size=65536, num_quantizers=4, use_code_agnostic_commit_loss=True, cosine_sim_project_in=True)
    # print(quantizer.codebook)
    audio_features = torch.rand(4,75,128)
    quantized, indices, entropy_aux_loss = quantizer(audio_features) 
    print(quantized.shape)
    print(entropy_aux_loss)








