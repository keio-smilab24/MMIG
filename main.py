# main.py
import hydra
import torch

import wandb
from config import get_config
from models.blip2_opt import AVBlip2OPT
from models.blip2_qformer import AVBlip2
from src.eval import first_eval, second_eval
from src.test import first_eval as test_first_eval
from src.test import first_eval_triple as test_first_eval_triple
from src.test import second_eval as test_second_eval
from src.train import first_stage, first_stage_triple, second_stage, third_stage
from validate.polos import Polos


def main():
    config = get_config()
    if config.mode == "first":
        wandb.init(project="blip2-first-scst", config=config)
        # wandb.init(project="test", config=config)
        first_stage(config)
    elif config.mode == "first-triple":
        wandb.init(project="blip2-first-scst", config=config)
        # wandb.init(project="test", config=config)
        first_stage_triple(config)
    elif config.mode == "second":
        wandb.init(project="blip2-second-scst", config=config)
        second_stage(config)
    elif config.mode == "third":
        wandb.init(project="blip2-third-scst", config=config)
        third_stage(config)
    elif config.mode == "first_eval":
        polos = Polos()
        wandb.init(project="blip2-first-eval", config=config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AVBlip2(config).to(device)
        model.load_state_dict(torch.load(config.pretrained_model_path))
        test_first_eval(config, model, polos=polos)
    elif config.mode == "first_eval_triple":
        polos = Polos()
        wandb.init(project="blip2-first-eval", config=config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AVBlip2(config).to(device)
        model.load_state_dict(torch.load(config.pretrained_model_path))
        test_first_eval_triple(config, model, polos=polos)
    elif config.mode == "second_eval":
        polos = Polos()
        wandb.init(project="blip2-second-eval", config=config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AVBlip2OPT(config).to(device)
        model.load_state_dict(torch.load(config.pretrained_model_path))
        test_second_eval(config, model, polos=polos)
    elif config.mode == "third_eval":
        polos = Polos()
        # wandb.init(project="blip2-third-eval", config=config)
        # wandb.init(project="ablation-eval", config=config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # device = torch.device("cpu")
        model = AVBlip2OPT(config).to(device)
        model.load_state_dict(torch.load(config.pretrained_model_path))
        test_second_eval(config, model, polos=polos)
    else:
        raise ValueError("Invalid mode selected")


if __name__ == "__main__":
    main()
