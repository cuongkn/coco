import rootutils
import torch
import torch.nn as nn
from torch.optim import Optimizer, lr_scheduler
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

class MelCompressionModule(LightningModule):
    def __init__(
            self, 
            net: nn.Module,
            optimizer: Optimizer,
            scheduler: lr_scheduler
        ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.net = net
