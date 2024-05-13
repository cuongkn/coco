import rootutils
import torch
from lightning import LightningModule

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


class WaveCompressionModule(LightningModule):
    