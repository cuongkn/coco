from math import ceil, log2
from functools import partial
from einops import einsum, rearrange, reduce
import torch
import torch.nn as nn
import torch.nn.functional as F


def exists(v):
    return v is not None

def default(*args):
    for arg in args:
        if exists(arg):
            return arg() if callable(arg) else arg
    return None

def log(t, eps = 1e-5):
    return t.clamp(min = eps).log()

def entropy(prob):
    return (-prob * log(prob)).sum(dim=-1)

class CosineSimLinear(nn.Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        scale = 1.
    ):
        super().__init__()
        self.scale = scale
        self.weight = nn.Parameter(torch.randn(dim_in, dim_out))

    def forward(self, x):
        x = F.normalize(x, dim = -1)
        w = F.normalize(self.weight, dim = 0)
        return (x @ w) * self.scale

class LFQ(nn.Module):
    def __init__(
            self, 
            dim = None, 
            codebook_size = None,
            entropy_loss_weight = 0.1,
            commitment_loss_weight = 0.25,
            diversity_gamma = 1.,
            num_codebooks = 1,
            codebook_scale = 1.,                        # for residual LFQ, codebook scaled down by 2x at each layer
            frac_per_sample_entropy = 1.,               # make less than 1. to only use a random fraction of the probs for per sample entropy
            use_code_agnostic_commit_loss = False,
            projection_has_bias = True,
            soft_clamp_input_value = None,
            cosine_sim_project_in = False,
            cosine_sim_project_in_scale = None,
        ) -> None:
        super().__init__()

        assert exists(dim) or exists(codebook_size), 'either dim or codebook_size must be specified for LFQ'
        assert not exists(codebook_size) or log2(codebook_size).is_integer(), f'your codebook size must be a power of 2 for lookup free quantization (suggested {2 ** ceil(log2(codebook_size))})'
        assert not exists(soft_clamp_input_value) or soft_clamp_input_value >= codebook_scale
        self.soft_clamp_input_value = soft_clamp_input_value
        self.frac_per_sample_entropy = frac_per_sample_entropy
        self.codebook_scale = codebook_scale
        self.dim = dim
        self.codebook_size = default(codebook_size, lambda: 2 ** self.dim)
        self.num_codebooks = num_codebooks

        codebook_dim = int(log2(self.codebook_size))
        codebook_dims = codebook_dim * self.num_codebooks
        dim = default(self.dim, codebook_dims)

        self.has_projections = dim != codebook_dims

        if cosine_sim_project_in:
            cosine_sim_project_in = default(cosine_sim_project_in_scale, codebook_scale)
            project_in_klass = partial(CosineSimLinear, scale = cosine_sim_project_in)
        else:
            project_in_klass = partial(nn.Linear, bias = projection_has_bias)

        self.project_in = project_in_klass(dim, codebook_dims) if self.has_projections else nn.Identity()
        if self.has_projections:
            self.project_out = nn.Sequential(
            nn.Linear(codebook_dims, codebook_dims, bias = projection_has_bias),
            nn.LeakyReLU(),
            nn.Linear(codebook_dims, codebook_dims, bias = projection_has_bias),
            nn.LeakyReLU(),
            nn.Linear(codebook_dims, dim, bias = projection_has_bias)
        )
        else:
            self.has_projections = nn.Sequential(
                nn.Linear(dim, dim, bias = projection_has_bias),
                nn.LeakyReLU(),
                nn.Linear(dim, dim, bias = projection_has_bias),
                nn.LeakyReLU(),
                nn.Linear(dim, dim, bias = projection_has_bias)
            )

        self.diversity_gamma = diversity_gamma
        self.entropy_loss_weight = entropy_loss_weight
        self.commitment_loss_weight = commitment_loss_weight
        self.use_code_agnostic_commit_loss = use_code_agnostic_commit_loss

        self.register_buffer('mask', 2 ** torch.arange(codebook_dim - 1, -1, -1))
        self.register_buffer('zero', torch.tensor(0.), persistent = False)
        all_codes = torch.arange(codebook_size)
        bits = ((all_codes[..., None].int() & self.mask) != 0).float()
        codebook = self.bits_to_codes(bits)
        self.register_buffer('codebook', codebook, persistent = False)

    def bits_to_codes(self, bits):
        return bits * self.codebook_scale * 2 - self.codebook_scale
    
    @property
    def dtype(self):
        return self.codebook.dtype
    
    def indices_to_codes(
        self,
        indices,
        project_out = True
    ):
        # indices to codes, which are bits of either -1 or 1

        bits = ((indices[..., None].int() & self.mask) != 0).to(self.dtype)

        codes = self.bits_to_codes(bits)

        codes = rearrange(codes, '... c d -> ... (c d)')

        # whether to project codes out to original dimensions
        # if the input feature dimensions were not log2(codebook size)

        if project_out:
            codes = self.project_out(codes)

        return codes
    
    def forward(self, x: torch.Tensor, inv_temperature=100.):
        assert x.shape[-1] == self.dim, f'expected dimension of {self.dim} but received {x.shape[-1]}'

        x = self.project_in(x)

        x = rearrange(x, 'b n (c d) -> b n c d', c = self.num_codebooks)

        original_input = x
    
        if exists(self.soft_clamp_input_value):
            clamp_value = self.soft_clamp_input_value
            x = (x / clamp_value).tanh() * clamp_value


        codebook_value = torch.ones_like(x) * self.codebook_scale
        quantized = torch.where(x > 0, codebook_value, -codebook_value)

        x = quantized

        indices = reduce((x > 0).int() * self.mask.int(), 'b n c d -> b n c', 'sum')
        indices = rearrange(indices, '... 1 -> ...')

        distance = -2 * einsum(original_input, self.codebook, '... i d, j d -> ... i j')
        prob = (-distance * inv_temperature).softmax(dim = -1)
        prob = rearrange(prob, 'b n ... -> (b n) ...')

        # whether to only use a fraction of probs, for reducing memory

        if self.frac_per_sample_entropy < 1.:
            num_tokens = prob.shape[0]
            num_sampled_tokens = int(num_tokens * self.frac_per_sample_entropy)
            rand_mask = torch.randn(num_tokens).argsort(dim = -1) < num_sampled_tokens
            per_sample_probs = prob[rand_mask]
        else:
            per_sample_probs = prob

        # calculate per sample entropy

        per_sample_entropy = entropy(per_sample_probs).mean()

        # distribution over all available tokens in the batch

        avg_prob = reduce(per_sample_probs, '... c d -> c d', 'mean')
        codebook_entropy = entropy(avg_prob).mean()

        # 1. entropy will be nudged to be low for each code, to encourage the network to output confident predictions
        # 2. codebook entropy will be nudged to be high, to encourage all codes to be uniformly used within the batch

        entropy_aux_loss = per_sample_entropy - self.diversity_gamma * codebook_entropy

        if self.use_code_agnostic_commit_loss:
            commit_loss = F.mse_loss(
                original_input ** 2,
                codebook_value ** 2,
                reduction = 'none'
            )
        else:
            commit_loss = F.mse_loss(original_input, quantized.detach(), reduction = 'none')
        
        commit_loss = commit_loss.mean()

        x = rearrange(x, 'b n c d -> b n (c d)')
        x = self.project_out(x)

        aux_loss = entropy_aux_loss * self.entropy_loss_weight + commit_loss * self.commitment_loss_weight

        return x, indices, aux_loss
    
if __name__ == "__main__":
    quantizer = LFQ(dim = 16, codebook_size=65536, use_code_agnostic_commit_loss=True, cosine_sim_project_in=True)
    # print(quantizer.codebook)
    audio_features = torch.rand(1,3,16)
    quantized, indices, entropy_aux_loss = quantizer(audio_features, inv_temperature=100.) 
    print(quantized.shape)
    print(indices.shape)
    print(entropy_aux_loss.shape)
