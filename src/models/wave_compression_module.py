import rootutils
import torch
import torch.nn as nn
from torch.optim import Optimizer, lr_scheduler
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio

from src.models.loss.utils import *

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.ae import WaveCompression
from src.models.discriminators.base import MultiDiscriminator
from src.models.discriminators.mpd import MultiPeriodDiscriminator
from src.models.discriminators.msstftd import MultiScaleSTFTDiscriminator
from src.models.metrics import cal_sisnr, cal_stoi, cal_pesq


class WaveCompressionModule(LightningModule):
    def __init__(
            self,
            index: int,
            optimizer_d: Optimizer,
            optimizer_g: Optimizer,
            scheduler_d: lr_scheduler,
            scheduler_g: lr_scheduler,
            net: nn.Module = WaveCompression,
            mpd: MultiDiscriminator = MultiPeriodDiscriminator,
            msd: MultiDiscriminator = MultiScaleSTFTDiscriminator,
            msstftd: MultiDiscriminator = MultiScaleSTFTDiscriminator
        ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.automatic_optimization = False
        self.index = index
        self.net = net
        self.mpd = mpd
        self.msd = msd
        self.msstftd = msstftd

        self.train_sisnr = ScaleInvariantSignalNoiseRatio()
        self.val_sisnr = ScaleInvariantSignalNoiseRatio()
        self.test_sisnr = ScaleInvariantSignalNoiseRatio()

        # self.train_stoi = cal_stoi
        # self.val_stoi = cal_stoi
        # self.test_stoi = cal_stoi

        # self.train_pesq = cal_pesq
        # self.val_pesq = cal_pesq
        # self.test_pesq = cal_pesq

        self.train_loss_d = MeanMetric()
        self.val_loss_d = MeanMetric()
        self.test_loss_d = MeanMetric()

        self.train_loss_g = MeanMetric()
        self.val_loss_g = MeanMetric()
        self.test_loss_g = MeanMetric()

        self.val_sisnr_best = MaxMetric()
        # self.val_stoi_best = MaxMetric()
        # self.val_pesq_best = MaxMetric()

        self.device_wrapper = nn.Parameter(torch.empty(0))

    def forward(self, x: torch.Tensor):
        x_hat, commit_losses =  self.net(x)
        return x_hat, commit_losses

    def on_train_start(self) -> None:
        self.val_loss_d.reset()
        self.val_loss_g.reset()
        self.val_sisnr.reset()
        # self.val_stoi.reset()
        # self.val_pesq.reset()
        self.val_sisnr_best.reset()
        # self.val_stoi_best.reset()
        # self.val_pesq_best.reset()
    
    def model_step(self, batch):        
        band = "band_" + str(self.index)
        x, sr, split = batch[3]["normalized_audio"][0], batch[1]["target_sr"], batch[self.index + 3][band][0]
        sr = int(sr[0].item())
        split_hat, commit_losses = self.forward(split)

        #mpd
        mpd_real_logits, mpd_real_fmap = self.mpd(split)
        mpd_gen_logits, mpd_gen_fmap = self.mpd(split_hat.detach())
        mpd_loss, mpd_loss_real, mpd_loss_gen = discriminator_loss(mpd_real_logits, mpd_gen_logits) 
        
        #msd
        msd_real_logits, msd_real_fmap = self.msd(split)
        msd_gen_logits, msd_gen_fmap = self.msd(split_hat.detach())
        msd_loss, msd_loss_real, msd_loss_gen = discriminator_loss(msd_real_logits, msd_gen_logits) 
        
        #msstftd
        msstftd_real_logits, msstftd_real_fmap = self.msstftd(split)
        msstftd_gen_logits, msstftd_gen_fmap = self.msstftd(split_hat.detach())
        msstftd_loss, msstftd_loss_real, msstftd_loss_gen = discriminator_loss(msstftd_real_logits, msstftd_gen_logits)     
        
        loss_d = mpd_loss + msd_loss + msstftd_loss

        recon_loss = reconstruction_loss(split, split_hat, sr=sr)
        
        feat_loss = feature_loss(mpd_real_fmap, mpd_gen_fmap) + feature_loss(msd_real_fmap, msd_gen_fmap) + feature_loss(msstftd_real_fmap, msstftd_gen_fmap)
        
        adv_mpd, _ = generator_loss(mpd_gen_logits)
        adv_msd, _ = generator_loss(msd_gen_logits)
        adv_msstftd, _ = generator_loss(msstftd_gen_logits)
        adv_loss = adv_mpd + adv_msd + adv_msstftd

        loss_g = recon_loss + feat_loss + adv_loss + commit_losses*10

        return loss_d, loss_g, split, split_hat, sr
    
    def training_step(self, batch, batch_idx: int):                      
        loss_d, loss_g, orig_x, recon_x, sr = self.model_step(batch)

        self.train_loss_g(loss_g)
        self.log("train/loss_g", self.train_loss_g,
                    on_step=True, on_epoch=True, prog_bar=True)

        self.train_loss_d(loss_d)
        self.log("train/loss_d", self.train_loss_d,
                    on_step=True, on_epoch=True, prog_bar=True)

        self.train_sisnr(orig_x, recon_x, device=self.device_wrapper.device)
        # train_stoi = self.train_stoi(orig_x.squeeze(1).cpu().numpy(), recon_x.squeeze(1).cpu().numpy(), sr)
        # train_pesq = self.train_pesq(orig_x.squeeze(1).cpu().numpy(), recon_x.squeeze(1).cpu().numpy(), sr)

        self.log("train/sisnr", self.train_sisnr,
                 on_step=False, on_epoch=True, prog_bar=True)
        # self.log("train/stoi", train_stoi,
        #          on_step=False, on_epoch=True, prog_bar=True)        
        # self.log("train/pesq", train_pesq,
        #          on_step=False, on_epoch=True, prog_bar=True)
        return {"loss_d": loss_d, "loss_g": loss_g, "targets": orig_x, "preds": recon_x}

    def on_train_epoch_end(self) -> None:
        "Lightning hook that is called when a training epoch ends."
        pass

    def validation_step(self, batch, batch_idx: int):
        loss_d, loss_g, recon_x, orig_x, sr = self.model_step(batch)

        self.val_loss_d(loss_d)
        self.log("val/loss_d", self.val_loss_d,
                 on_step=True, on_epoch=True, prog_bar=True)
        
        self.val_loss_g(loss_g)
        self.log("val/loss_g", self.val_loss_g,
                 on_step=True, on_epoch=True, prog_bar=True)

        self.val_sisnr = self.val_sisnr(orig_x, recon_x, device=self.device_wrapper.device)
        # val_stoi = self.val_stoi(orig_x.squeeze(1).cpu().numpy(), recon_x.squeeze(1).cpu().numpy(), sr)
        # val_pesq = self.val_pesq(orig_x.squeeze(1).cpu().numpy(), recon_x.squeeze(1).cpu().numpy(), sr)

        self.log("val/sisnr", self.val_sisnr,
                 on_step=True, on_epoch=True, prog_bar=True)
        # self.log("val/stoi", val_stoi,
        #          on_step=True, on_epoch=True, prog_bar=True)        
        # self.log("val/pesq", val_pesq,
        #          on_step=True, on_epoch=True, prog_bar=True)

        return {"loss_d": loss_d, 'loss_g': loss_g}
    
    def on_validation_epoch_end(self):
        sisnr = self.val_sisnr.compute()
        self.val_sisnr_best(sisnr)

        # stoi = self.val_stoi.compute()
        # self.val_stoi_best(stoi)

        # pesq = self.val_pesq.compute()
        # self.val_pesq_best(pesq)

        self.log("val/sisnr_best", self.val_sisnr_best.compute(), prog_bar=True, sync_dist=True)
        self.log("val/stoi_best", self.val_stoi_best.compute(), prog_bar=True, sync_dist=True)
        self.log("val/pesq_best", self.val_pesq_best.compute(), prog_bar=True, sync_dist=True)

    def test_step(self, batch, batch_idx: int):
        loss_d, loss_g, recon_x, orig_x, sr = self.model_step(batch)

        self.test_loss_d(loss_d)
        self.log("test/loss_d", self.test_loss_d,
                 on_step=True, on_epoch=True, prog_bar=True)

        self.test_loss_g(loss_g)
        self.log("test/loss_g", self.test_loss_g,
                 on_step=True, on_epoch=True, prog_bar=True)
        
        self.test_sisnr = self.test_sisnr(orig_x, recon_x, device=self.device_wrapper.device)
        # test_stoi = self.test_stoi(orig_x.squeeze(1).cpu().numpy(), recon_x.squeeze(1).cpu().numpy(), sr)
        # test_pesq = self.test_pesq(orig_x.squeeze(1).cpu().numpy(), recon_x.squeeze(1).cpu().numpy(), sr)

        self.log("test/sisnr", self.test_sisnr,
                 on_step=True, on_epoch=True, prog_bar=True)
        # self.log("test/stoi", test_stoi,
        #          on_step=True, on_epoch=True, prog_bar=True)        
        # self.log("test/pesq", test_pesq,
        #          on_step=True, on_epoch=True, prog_bar=True)

        return {"loss_d": loss_d, 'loss_g': loss_g}

    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        pass

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        _, _, recon_x, _, _ = self.model_step(batch)
        return recon_x 
    
    def configure_optimizers(self):
        optimizer_d = self.hparams.optimizer_d(params=list(self.mpd.parameters()) +  list(self.msd.parameters()) + list(self.msstftd.parameters()))
        optimizer_g = self.hparams.optimizer_g(params=self.net.parameters())
        if self.hparams.scheduler_d is not None and self.hparams.scheduler_g is not None:
            scheduler_d = self.hparams.scheduler_d(optimizer=optimizer_d)
            scheduler_g = self.hparams.scheduler_g(optimizer=optimizer_g)
            dict_scheduler_d = {
                "scheduler": scheduler_g,
                "monitor": "val/loss_g",
                "interval": "step",
                "frequency": 1,
            }
            dict_scheduler_g = {
                "scheduler": scheduler_d,
                "monitor": "val/loss_d",
                "interval": "step",
                "frequency": 1,
            }
            return [optimizer_g, optimizer_d], [dict_scheduler_d, dict_scheduler_g]
        return [optimizer_g, optimizer_d], []