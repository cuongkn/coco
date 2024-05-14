import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.vae.autoencoder import AutoencoderKL

checkpoint = torch.load('ckpt/diffusion_pytorch_model.bin')
print(type(checkpoint))
model = AutoencoderKL.load_state_dict(state_dict=checkpoint)
# model.load_state_dict(checkpoint)
print(model)
