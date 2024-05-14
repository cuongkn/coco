import numpy as np
import rootutils
import torch
import torch.nn as nn
from torch.optim import Optimizer, lr_scheduler
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric, MinMetric
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.metrics.rvm import RelativeVolumeMel


class EncodecWaveCompressionModule(LightningModule):
    def __init__(
            self, 
            net: nn.Module,
            optimizer: Optimizer,
            scheduler: lr_scheduler
        ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=['net'])

        self.net = net

        self.train_sisnr = ScaleInvariantSignalNoiseRatio()
        self.val_sisnr = ScaleInvariantSignalNoiseRatio()
        self.test_sisnr = ScaleInvariantSignalNoiseRatio()

        self.train_rvm = RelativeVolumeMel()
        self.val_rvm = RelativeVolumeMel()
        self.test_rvm = RelativeVolumeMel()

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.val_sisnr_best = MaxMetric()

        self.device_wrapper = nn.Parameter(torch.empty(0))

    def forward(self, x: torch.Tensor):
        x, commit_losses =  self.net(x)
        return x, commit_losses

    def on_train_start(self) -> None:
        self.val_loss.reset()
        self.val_sisnr_best.reset()
    
    def model_step(self, batch):        
        x, sr = batch[1]["normalized_audio"], batch[0]["target_sr"]

        sr = int(sr[0].item())
        
        x_hat, commit_losses = self.forward(x)

        return commit_losses.mean(), x, x_hat
    
    def training_step(self, batch, batch_idx: int):                      
        commit_losses, orig_x, recon_x = self.model_step(batch)

        self.train_loss(commit_losses)
        self.log("train/loss", self.train_loss,
                    on_step=True, on_epoch=True, prog_bar=True)

        self.train_sisnr(orig_x, recon_x)
        self.log("train/sisnr", self.train_sisnr,
                 on_step=True, on_epoch=True, prog_bar=True)
        
        self.train_rvm(recon_x, orig_x)
        self.log("train/rvm", self.train_rvm['rvm'],
                 on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/rvm_0", self.train_rvm['rvm_0'],
                 on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/rvm_1", self.train_rvm['rvm_1'],
                 on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/rvm_2", self.train_rvm['rvm_2'],
                 on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/rvm_3", self.train_rvm['rvm_3'],
                 on_step=True, on_epoch=True, prog_bar=True)

        return {"loss": commit_losses}

    def on_train_epoch_end(self) -> None:
        "Lightning hook that is called when a training epoch ends."
        pass

    def validation_step(self, batch, batch_idx: int):
        commit_losses, orig_x, recon_x = self.model_step(batch)

        self.val_loss(commit_losses)
        self.log("val/loss", self.val_loss,
                 on_step=True, on_epoch=True, prog_bar=True)

        self.val_sisnr(orig_x, recon_x)
        self.log("val/sisnr", self.val_sisnr,
                 on_step=True, on_epoch=True, prog_bar=True)
        
        self.val_rvm(recon_x, orig_x)
        self.log("val/rvm", self.val_rvm,
                 on_step=True, on_epoch=True, prog_bar=True)
        # self.log("val/rvm", self.val_rvm['rvm'],
        #          on_step=True, on_epoch=True, prog_bar=True)
        # self.log("val/rvm_0", self.val_rvm['rvm_0'],
        #          on_step=True, on_epoch=True, prog_bar=True)
        # self.log("val/rvm_1", self.val_rvm['rvm_1'],
        #          on_step=True, on_epoch=True, prog_bar=True)
        # self.log("val/rvm_2", self.val_rvm['rvm_2'],
        #                 on_step=True, on_epoch=True, prog_bar=True)
        # self.log("val/rvm_3", self.val_rvm['rvm_3'],
        #                 on_step=True, on_epoch=True, prog_bar=True)


        return {"loss": commit_losses}
    
    def on_validation_epoch_end(self):
        sisnr = self.val_sisnr.compute()
        self.val_sisnr_best(sisnr)

        self.log("val/sisnr_best", self.val_sisnr_best.compute(), prog_bar=True, sync_dist=True)
        pass

    def test_step(self, batch, batch_idx: int):
        commit_losses, orig_x, recon_x = self.model_step(batch)

        self.test_loss(commit_losses)
        self.log("test/loss", self.test_loss,
                 on_step=True, on_epoch=True, prog_bar=True)
        
        self.test_sisnr(orig_x, recon_x)
        self.log("test/sisnr", self.test_sisnr,
                 on_step=True, on_epoch=True, prog_bar=True)
        
        self.test_rvm(recon_x, orig_x)
        self.log("test/rvm", self.test_rvm['rvm'],
                 on_step=True, on_epoch=True, prog_bar=True)
        self.log("test/rvm_0", self.test_rvm['rvm_0'],
                 on_step=True, on_epoch=True, prog_bar=True)
        self.log("test/rvm_1", self.test_rvm['rvm_1'],
                 on_step=True, on_epoch=True, prog_bar=True)
        self.log("test/rvm_2", self.test_rvm['rvm_2'],
                 on_step=True, on_epoch=True, prog_bar=True)
        self.log("test/rvm_3", self.test_rvm['rvm_3'],
                 on_step=True, on_epoch=True, prog_bar=True)
        return {"loss": commit_losses}

    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        pass

    # def predict_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
    #     _, _, recon_x, _ = self.model_step(batch)
    #     return recon_x 
    
    def configure_optimizers(self):
        optimizer = self.hparams.optimizer(params=self.net.quantizer.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)

            dict_scheduler = {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": "step",
                "frequency": 1,
            }

            return {"optimizer": optimizer, "lr_scheduler": dict_scheduler}
        return {"optimizer": optimizer}
