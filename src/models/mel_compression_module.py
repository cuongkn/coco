import rootutils
import torch
import torch.nn as nn
from torch.optim import Optimizer, lr_scheduler
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanAbsoluteError, MeanMetric, MinMetric

from src.models.vae.utils import TacotronSTFT, get_mel_from_wav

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

        # metric objects for calculating and averaging MAE across batches
        self.train_mae = MeanAbsoluteError()
        self.val_mae = MeanAbsoluteError()
        self.test_mae = MeanAbsoluteError()

        # for averaging loss across batches
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        # for tracking best so far validation MAE
        self.val_mae_best = MinMetric()

        self.device_wrapper = nn.Parameter(torch.empty(0))

    def forward(self, x: torch.Tensor):
        x_hat, commit_losses =  self.net(x)
        return x_hat, commit_losses

    def on_train_start(self) -> None:
        self.val_loss.reset()
        self.val_mae_best.reset()
    
    def model_step(self, batch):        
        x, sr = batch[1]["normalized_audio"], batch[0]["target_sr"]

        sr = int(sr[0].item())

        stft = TacotronSTFT(filter_length=1024,
            hop_length=160,
            win_length=1024,
            n_mel_channels=64,
            sampling_rate=sr,
            mel_fmin=0,
            mel_fmax=8000,)
        cache = []
        for item in x:
            item, _, _ = get_mel_from_wav(item.cpu().squeeze(), stft)
            cache.append(item)

        x_hat, commit_losses = self.forward(torch.Tensor(cache).to(self.device_wrapper))

        return commit_losses.mean(), cache, x_hat, sr
    
    def training_step(self, batch, batch_idx: int):                      
        commit_losses, orig_x, recon_x, sr = self.model_step(batch)

        self.train_loss(commit_losses)
        self.log("train/loss", self.train_loss,
                    on_step=True, on_epoch=True, prog_bar=True)

        # self.train_mae(orig_x, recon_x)
        # self.log("train/mae", self.train_mae,
        #          on_step=False, on_epoch=True, prog_bar=True)

        return {"loss": commit_losses, "targets": orig_x, "preds": recon_x}

    def on_train_epoch_end(self) -> None:
        "Lightning hook that is called when a training epoch ends."
        pass

    def validation_step(self, batch, batch_idx: int):
        commit_losses, orig_x, recon_x, sr = self.model_step(batch)

        self.val_loss(commit_losses)
        self.log("val/loss", self.val_loss,
                 on_step=True, on_epoch=True, prog_bar=True)

        # self.val_mae(orig_x, recon_x)

        # self.log("val/mae", self.val_mae,
        #          on_step=True, on_epoch=True, prog_bar=True)

        return {"loss": commit_losses}
    
    def on_validation_epoch_end(self):
        # mae = self.val_mae.compute()
        # self.val_mae_best(mae)

        # self.log("val/mae_best", self.val_mae_best.compute(), prog_bar=True, sync_dist=True)
        pass

    def test_step(self, batch, batch_idx: int):
        commit_losses, orig_x, recon_x, sr = self.model_step(batch)

        self.test_loss(commit_losses)
        self.log("test/loss", self.test_loss,
                 on_step=True, on_epoch=True, prog_bar=True)
        
        # self.test_mae(orig_x, recon_x)

        # self.log("test/mae", self.test_mae,
        #          on_step=True, on_epoch=True, prog_bar=True)

        return {"loss": commit_losses}

    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        pass

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        _, _, recon_x, _ = self.model_step(batch)
        return recon_x 
    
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
