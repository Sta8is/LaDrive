"""Training entry point (NAVSIM v2 devkit on PYTHONPATH; see scripts/train_navsim.sh).

Same as navsim/planning/script/run_training.py, with two differences:
  * the Lightning module logs every loss term the agent returns (LaDrive returns a dict, NAVSIM expects a tensor),
  * `+resume_ckpt=<path>` resumes an interrupted run (optimizer, scheduler and step restored).
The configuration is NAVSIM's `default_training`; the agent config comes from configs/agent/.
"""
import logging

import hydra
import pytorch_lightning as pl
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from navsim.planning.script.run_training import build_datasets
from navsim.planning.training.agent_lightning_module import AgentLightningModule

logger = logging.getLogger(__name__)


class LaDriveLightningModule(AgentLightningModule):
    def _step(self, batch, logging_prefix):
        features, targets = batch
        losses = self.agent.compute_loss(features, targets, self.agent.forward(features))
        for name, value in losses.items():
            self.log(f"{logging_prefix}/{name}", value, on_step=True, on_epoch=True,
                     prog_bar=name in ("loss", "action_loss", "video_loss"), sync_dist=True)
        return losses["loss"]


@hydra.main(config_path="pkg://navsim.planning.script.config.training", config_name="default_training", version_base=None)
def main(cfg: DictConfig) -> None:
    pl.seed_everything(cfg.seed, workers=True)
    logger.info("Results are stored in %s", cfg.output_dir)
    agent = instantiate(cfg.agent)
    module = LaDriveLightningModule(agent=agent)
    train_data, val_data = build_datasets(cfg, agent)
    logger.info("Training samples: %d, validation samples: %d", len(train_data), len(val_data))
    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks())
    trainer.fit(
        model=module,
        train_dataloaders=DataLoader(train_data, **cfg.dataloader.params, shuffle=True),
        val_dataloaders=DataLoader(val_data, **cfg.dataloader.params, shuffle=False),
        ckpt_path=cfg.get("resume_ckpt", None),
    )


if __name__ == "__main__":
    main()
