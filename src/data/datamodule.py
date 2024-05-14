from typing import Any, Dict, Optional
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.dataset import AudioDataset


class DataModule(LightningDataModule):
    def __init__(
            self,
            batch_size: int = 32,
            num_workers: int = 4,
            pin_memory: bool = False,
            persistent_workers: bool = True
            ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
    
    def setup(self, stage: Optional[str] = None):
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by lightning with both `trainer.fit()` and `trainer.test()`, so be
        careful not to execute things like random split twice!
        """
        # load and split datasets only if not loaded already
        if not self.data_train and not self.data_val and not self.data_test:
            self.data_train = AudioDataset(type="train")
            self.data_val = AudioDataset(type="val")
            self.data_test = AudioDataset(type="test")

    def train_dataloader(self):
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.persistent_workers,
            shuffle=True,
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.persistent_workers,
            shuffle=False,
        )

    def test_dataloader(self):
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.persistent_workers,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None):
        """Clean up after fit or test."""
        pass

    def state_dict(self):
        """Extra things to save to checkpoint."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Things to do when loading checkpoint."""
        pass


if __name__ == "__main__":
    import rootutils
    from omegaconf import DictConfig
    import hydra

    path = rootutils.find_root(search_from=__file__, indicator=".project-root")
    config_path = str(path / "configs" / "data")

    @hydra.main(version_base="1.3", config_path=config_path, config_name="default.yaml")
    def main(cfg: DictConfig):
        print(cfg)
        datamodule: LightningDataModule = hydra.utils.instantiate(cfg)
        datamodule.setup()

        train_loader = datamodule.train_dataloader()
        val_loader = datamodule.val_dataloader()
        test_loader = datamodule.test_dataloader()

        print("number of batches: ", len(train_loader))

        batch = next(iter(train_loader))
        print(f'type of batch: {type(batch)}') # list
        print(f'len of batch: {len(batch)}') 
        # print(f'type of each element in batch: {type(batch[0])}') # Tensor
        # print(f'shape of the first element in batch: {batch[0].shape}') # [16, 1, 64000] = [batch_size, channel, n_samples]
        # print(f'shape of the second element in batch: {batch[1].shape}') # [16] 
        # print(f'value of the second element in each batch: {batch[1][0]}') # 16000 = sampling rate

    main()