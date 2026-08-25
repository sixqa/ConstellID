import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.common.training import (
    EarlyStopping,
    ExperimentModule,
    JsonLogger,
    ModelCheckpoint,
    NativeTrainer,
)


class TinyExperiment(ExperimentModule):
    def __init__(self) -> None:
        super().__init__()
        self.layer = torch.nn.Linear(2, 2)
        self.validation_scores: list[torch.Tensor] = []

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-2)

    def training_step(self, batch, batch_index):
        del batch_index
        features, labels = batch
        return torch.nn.functional.cross_entropy(self.layer(features), labels)

    def validation_step(self, batch, batch_index):
        del batch_index
        features, labels = batch
        predictions = self.layer(features).argmax(dim=1)
        self.validation_scores.append((predictions == labels).float().mean())

    def on_validation_epoch_end(self):
        self.log("val_accuracy", torch.stack(self.validation_scores).mean())
        self.validation_scores.clear()

    def predict_step(self, batch, batch_index):
        del batch_index
        return self.layer(batch[0])


def test_native_experiment_runner_writes_json_and_checkpoint(tmp_path) -> None:
    loader = DataLoader(
        TensorDataset(torch.randn(8, 2), torch.randint(0, 2, (8,))),
        batch_size=4,
    )
    logger = JsonLogger(tmp_path, "tiny")
    checkpoint = ModelCheckpoint(dirpath=logger.directory)
    trainer = NativeTrainer(
        max_epochs=1,
        logger=logger,
        callbacks=[checkpoint, EarlyStopping(patience=2)],
    )
    model = TinyExperiment()

    trainer.fit(model, loader, loader)

    assert logger.path.is_file()
    assert (logger.directory / "last.pt").is_file()
    assert len(trainer.predict(model, loader)) == 2
