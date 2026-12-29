"""Train either model from a prepared public plan."""
import hydra
from omegaconf import DictConfig


@hydra.main(version_base="1.3", config_path="configs", config_name="train_packed")
def main(cfg: DictConfig):
    from wm_common.training.trainer import fit
    fit(cfg)


if __name__ == "__main__":
    main()
