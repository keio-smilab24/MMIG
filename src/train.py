import datetime
import multiprocessing
import os

import torch
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.spice.spice import Spice
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import wandb
from datasets.blip_dataloader import BLIP2Dataset, blip2_collate_fn
from datasets.caption.coco import build_coco_dataloaders
from datasets.caption.field import TextField

# from datasets.caption.metrics import Cider, PTBTokenizer
from models.blip2_opt import AVBlip2OPT
from models.blip2_qformer import AVBlip2
from src.eval import first_eval, first_triple_eval, second_eval, third_eval
from utils.cap_scheduler import CosineLRScheduler
from validate.polos import Polos


def first_stage(cfg):
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    polos = Polos()
    model = AVBlip2(cfg).to(device)
    if cfg.pretrained_model_path:
        model.load_state_dict(torch.load(cfg.pretrained_model_path))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    writer = SummaryWriter()

    dataset = BLIP2Dataset(cfg, cfg.train_json_file, subset="train")
    data_loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=blip2_collate_fn
    )

    best_score = float("-inf")
    os.makedirs("pretrained_models", exist_ok=True)

    for epoch in range(cfg.num_epochs):
        model.train()
        # torch.autograd.set_detect_anomaly(True)
        total_loss_num = 0
        loss_itc_num = 0
        loss_itm_num = 0
        loss_lm_num = 0
        batch_num = 0
        for batch_idx, batch in tqdm(enumerate(data_loader), total=len(data_loader)):
            optimizer.zero_grad()
            total_loss, loss_itc, loss_itm, loss_lm = model.first(
                batch, batch["caption"]
            )
            total_loss.backward()
            optimizer.step()
            total_loss_num += total_loss.item()
            loss_itc_num += loss_itc.item()
            loss_itm_num += loss_itm.item()
            loss_lm_num += loss_lm.item()
            batch_num += 1

            writer.add_scalar(
                "Total Loss", total_loss.item(), epoch * len(data_loader) + batch_idx
            )
            writer.add_scalar(
                "Loss_itc", loss_itc.item(), epoch * len(data_loader) + batch_idx
            )
            writer.add_scalar(
                "Loss_itm", loss_itm.item(), epoch * len(data_loader) + batch_idx
            )
            writer.add_scalar(
                "Loss_lm", loss_lm.item(), epoch * len(data_loader) + batch_idx
            )

        print(f"total_loss: {total_loss_num/batch_num}")

        scores, polos_scores, polos_scores_dest = first_eval(
            cfg, model, epoch, polos, writer
        )
        bleu_1 = scores["bleu_1"]
        bleu_2 = scores["bleu_2"]
        bleu_3 = scores["bleu_3"]
        bleu_4 = scores["bleu_4"]
        meteor = scores["meteor"]
        rouge = scores["rouge_l"]
        cider = scores["cider"]
        spice = scores["spice"]
        print(
            f"Evaluation Score of epoch {epoch}: BLEU4: {bleu_4}, METEOR: {meteor}, ROUGE: {rouge}, CIDEr: {cider}, SPICE: {spice},Polos: {polos_scores}"
        )
        writer.add_scalar("Evaluation/BLEU1", bleu_1, epoch)
        writer.add_scalar("Evaluation/BLEU2", bleu_2, epoch)
        writer.add_scalar("Evaluation/BLEU3", bleu_3, epoch)
        writer.add_scalar("Evaluation/BLEU4", bleu_4, epoch)
        writer.add_scalar("Evaluation/METEOR", meteor, epoch)
        writer.add_scalar("Evaluation/ROUGE", rouge, epoch)
        writer.add_scalar("Evaluation/CIDEr", cider, epoch)
        writer.add_scalar("Evaluation/Spice", spice, epoch)
        main_metrics = polos_scores + polos_scores_dest

        if cfg.wandb:
            wandb.log(
                {
                    "Total Loss": total_loss_num / batch_num,
                    "Loss_itc": loss_itc_num / batch_num,
                    "Loss_itm": loss_itm_num / batch_num,
                    "Loss_lm": loss_lm_num / batch_num,
                    "Evaluation/BLEU1": bleu_1,
                    "Evaluation/BLEU2": bleu_2,
                    "Evaluation/BLEU3": bleu_3,
                    "Evaluation/BLEU4": bleu_4,
                    "Evaluation/METEOR": meteor,
                    "Evaluation/ROUGE": rouge,
                    "Evaluation/CIDEr": cider,
                    "Evaluation/Spice": spice,
                    "Evaluation/Polos": polos_scores,
                    "Evaluation/Polos_dest": polos_scores_dest,
                },
                step=epoch,
            )
        if main_metrics > best_score:
            best_score = main_metrics
            best_model_path = os.path.join(
                cfg.model_path, f"model_epoch_{current_time}-first.pth"
            )
            torch.save(model.state_dict(), best_model_path)

    writer.close()


def first_stage_triple(cfg):
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    polos = Polos()
    model = AVBlip2(cfg).to(device)
    if cfg.pretrained_model_path:
        model.load_state_dict(torch.load(cfg.pretrained_model_path))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    writer = SummaryWriter()

    dataset = BLIP2Dataset(cfg, cfg.train_json_file, subset="train")
    data_loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=blip2_collate_fn
    )

    best_score = float("-inf")
    os.makedirs("pretrained_models", exist_ok=True)

    for epoch in range(cfg.num_epochs):
        model.train()
        # torch.autograd.set_detect_anomaly(True)
        total_loss_num = 0
        loss_itc_num = 0
        loss_itm_num = 0
        loss_lm_num = 0
        batch_num = 0
        for batch_idx, batch in tqdm(enumerate(data_loader), total=len(data_loader)):
            optimizer.zero_grad()
            total_loss, loss_itc, loss_itm, loss_lm = model.first_triple(
                batch, batch["caption"]
            )
            total_loss.backward()
            optimizer.step()
            total_loss_num += total_loss.item()
            loss_itc_num += loss_itc.item()
            loss_itm_num += loss_itm.item()
            loss_lm_num += loss_lm.item()
            batch_num += 1

            writer.add_scalar(
                "Total Loss", total_loss.item(), epoch * len(data_loader) + batch_idx
            )
            writer.add_scalar(
                "Loss_itc", loss_itc.item(), epoch * len(data_loader) + batch_idx
            )
            writer.add_scalar(
                "Loss_itm", loss_itm.item(), epoch * len(data_loader) + batch_idx
            )
            writer.add_scalar(
                "Loss_lm", loss_lm.item(), epoch * len(data_loader) + batch_idx
            )
            wandb.log(
                {
                    "Total Loss": total_loss_num / batch_num,
                    "Loss_itc": loss_itc_num / batch_num,
                    "Loss_itm": loss_itm_num / batch_num,
                    "Loss_lm": loss_lm_num / batch_num,
                },
            )

        print(f"total_loss: {total_loss_num/batch_num}")

        scores, polos_scores, polos_scores_dest = first_triple_eval(
            cfg, model, epoch, polos, writer
        )
        bleu_1 = scores["bleu_1"]
        bleu_2 = scores["bleu_2"]
        bleu_3 = scores["bleu_3"]
        bleu_4 = scores["bleu_4"]
        meteor = scores["meteor"]
        rouge = scores["rouge_l"]
        cider = scores["cider"]
        spice = scores["spice"]
        print(
            f"Evaluation Score of epoch {epoch}: BLEU4: {bleu_4}, METEOR: {meteor}, ROUGE: {rouge}, CIDEr: {cider}, SPICE: {spice},Polos: {polos_scores}"
        )
        writer.add_scalar("Evaluation/BLEU1", bleu_1, epoch)
        writer.add_scalar("Evaluation/BLEU2", bleu_2, epoch)
        writer.add_scalar("Evaluation/BLEU3", bleu_3, epoch)
        writer.add_scalar("Evaluation/BLEU4", bleu_4, epoch)
        writer.add_scalar("Evaluation/METEOR", meteor, epoch)
        writer.add_scalar("Evaluation/ROUGE", rouge, epoch)
        writer.add_scalar("Evaluation/CIDEr", cider, epoch)
        writer.add_scalar("Evaluation/Spice", spice, epoch)
        main_metrics = polos_scores + polos_scores_dest

        if cfg.wandb:
            wandb.log(
                {
                    "Total Loss": total_loss_num / batch_num,
                    "Loss_itc": loss_itc_num / batch_num,
                    "Loss_itm": loss_itm_num / batch_num,
                    "Loss_lm": loss_lm_num / batch_num,
                    "Evaluation/BLEU1": bleu_1,
                    "Evaluation/BLEU2": bleu_2,
                    "Evaluation/BLEU3": bleu_3,
                    "Evaluation/BLEU4": bleu_4,
                    "Evaluation/METEOR": meteor,
                    "Evaluation/ROUGE": rouge,
                    "Evaluation/CIDEr": cider,
                    "Evaluation/Spice": spice,
                    "Evaluation/Polos": polos_scores,
                    "Evaluation/Polos_dest": polos_scores_dest,
                },
                step=epoch,
            )
        if main_metrics > best_score:
            best_score = main_metrics
            best_model_path = os.path.join(
                cfg.model_path, f"model_epoch_{current_time}-first.pth"
            )
            torch.save(model.state_dict(), best_model_path)

    writer.close()


def second_stage(cfg):
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    polos = Polos()
    model = AVBlip2OPT(cfg).to(device)
    if cfg.pretrained_model_path:
        model.load_pretrained_weights(cfg.pretrained_model_path, "Qformer")

    if cfg.pretrained_second_model_path:
        model.load_pretrained_weights(cfg.pretrained_second_model_path, "Qformer2")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    writer = SummaryWriter()

    dataset = BLIP2Dataset(cfg, cfg.train_json_file, subset="train")
    data_loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=blip2_collate_fn
    )

    best_score = float("-inf")
    os.makedirs("pretrained_models", exist_ok=True)

    for epoch in range(cfg.num_epochs):
        model.train()
        # torch.autograd.set_detect_anomaly(True)
        total_loss_num = 0
        batch_num = 0
        for batch_idx, batch in tqdm(enumerate(data_loader), total=len(data_loader)):
            optimizer.zero_grad()

            total_loss = model.second(batch, batch["caption"])
            total_loss.backward()
            optimizer.step()
            total_loss_num += total_loss.item()
            batch_num += 1

            writer.add_scalar(
                "Total Loss", total_loss.item(), epoch * len(data_loader) + batch_idx
            )

        print(f"total_loss: {total_loss_num/batch_num}")
        score, polos_score, polos_score_dest = second_eval(
            cfg, model, epoch, polos, writer
        )
        bleu_1 = score["bleu_1"]
        bleu_2 = score["bleu_2"]
        bleu_3 = score["bleu_3"]
        bleu_4 = score["bleu_4"]
        meteor = score["meteor"]
        rouge = score["rouge_l"]
        cider = score["cider"]
        spice = score["spice"]
        print(
            f"Evaluation Score of epoch {epoch}: BLEU4: {bleu_4}, METEOR: {meteor}, ROUGE: {rouge}, CIDEr: {cider}, Spice: {spice}, Polos: {polos_score}"
        )
        writer.add_scalar("Evaluation/BLEU1", bleu_1, epoch)
        writer.add_scalar("Evaluation/BLEU2", bleu_2, epoch)
        writer.add_scalar("Evaluation/BLEU3", bleu_3, epoch)
        writer.add_scalar("Evaluation/BLEU4", bleu_4, epoch)
        writer.add_scalar("Evaluation/METEOR", meteor, epoch)
        writer.add_scalar("Evaluation/ROUGE", rouge, epoch)
        writer.add_scalar("Evaluation/CIDEr", cider, epoch)
        writer.add_scalar("Evaluation/Spice", spice, epoch)
        main_metrics = polos_score + polos_score_dest
        wandb.log(
            {
                "Total Loss": total_loss_num / batch_num,
                "Evaluation/BLEU1": bleu_1,
                "Evaluation/BLEU2": bleu_2,
                "Evaluation/BLEU3": bleu_3,
                "Evaluation/BLEU4": bleu_4,
                "Evaluation/METEOR": meteor,
                "Evaluation/ROUGE": rouge,
                "Evaluation/CIDEr": cider,
                "Evaluation/Spice": spice,
                "Evaluation/Polos": polos_score,
                "Evaluation/Polos_dest": polos_score_dest,
            },
            step=epoch,
        )
        if main_metrics > best_score:
            best_score = main_metrics
            best_model_path = os.path.join(
                cfg.model_path, f"model_epoch_{epoch}_{current_time}-second.pth"
            )
            torch.save(model.state_dict(), best_model_path)

    writer.close()


def third_stage(cfg):
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    polos = Polos()
    model = AVBlip2OPT(cfg).to(device)
    if cfg.pretrained_model_path:
        pretrained = torch.load(cfg.pretrained_model_path)
        state_dict = model.state_dict()
        filtered_state_dict = {k: v for k, v in pretrained.items() if k in state_dict}
        model.load_state_dict(filtered_state_dict, strict=False)
    else:
        print("Please specify the pre-trained model")
        exit()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    dataset = BLIP2Dataset(cfg, cfg.train_json_file, subset="train")
    data_loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=blip2_collate_fn
    )
    best_score = float("-inf")
    reward_baseline = 0
    for epoch in range(cfg.num_epochs):
        model.train()
        total_loss_num = 0
        batch_num = 0
        for batch_idx, batch in tqdm(enumerate(data_loader), total=len(data_loader)):
            optimizer.zero_grad()
            b_s = batch["clip_feature"].size(0)
            loss = model.third(
                batch,
                batch["caption"],
                polos,
                b_s,
            )
            loss.backward()
            optimizer.step()
            total_loss_num += loss.item()
            batch_num += 1
            wandb.log(
                {
                    "Total Loss": total_loss_num / batch_num,
                },
            )
            if batch_idx % 150 == 0:
                score, polos_score, polos_score_dest = third_eval(
                    cfg, model, epoch, polos
                )
                bleu_1 = score["bleu_1"]
                bleu_2 = score["bleu_2"]
                bleu_3 = score["bleu_3"]
                bleu_4 = score["bleu_4"]
                meteor = score["meteor"]
                rouge = score["rouge_l"]
                cider = score["cider"]
                spice = score["spice"]
                print(
                    f"Evaluation Score of epoch {epoch}, batch {batch_idx}: BLEU4: {bleu_4}, METEOR: {meteor}, ROUGE: {rouge}, CIDEr: {cider}, Spice: {spice}, Polos: {polos_score}"
                )
                wandb.log(
                    {
                        "Total Loss": total_loss_num / batch_num,
                        "Evaluation/BLEU1": bleu_1,
                        "Evaluation/BLEU2": bleu_2,
                        "Evaluation/BLEU3": bleu_3,
                        "Evaluation/BLEU4": bleu_4,
                        "Evaluation/METEOR": meteor,
                        "Evaluation/ROUGE": rouge,
                        "Evaluation/CIDEr": cider,
                        "Evaluation/Spice": spice,
                        "Evaluation/Polos": polos_score,
                        "Evaluation/Polos_dest": polos_score_dest,
                    }
                    # step=epoch * len(data_loader) + batch_idx,
                )
                main_metrics = polos_score + polos_score_dest
                if main_metrics > best_score:
                    best_score = main_metrics
                    best_model_path = os.path.join(
                        cfg.model_path, f"model_epoch_{epoch}_{current_time}-third.pth"
                    )
                    torch.save(model.state_dict(), best_model_path)
        score, polos_score, polos_score_dest = third_eval(cfg, model, epoch, polos)
        bleu_1 = score["bleu_1"]
        bleu_2 = score["bleu_2"]
        bleu_3 = score["bleu_3"]
        bleu_4 = score["bleu_4"]
        meteor = score["meteor"]
        rouge = score["rouge_l"]
        cider = score["cider"]
        spice = score["spice"]
        # print(
        #     f"Evaluation Score of epoch {epoch}: BLEU4: {bleu_4}, ROUGE: {rouge}, CIDEr: {cider}, Spice: {spice}, Polos: {polos_score}"
        # )
        print(
            f"Evaluation Score of epoch {epoch}: BLEU4: {bleu_4}, METEOR: {meteor}, ROUGE: {rouge}, CIDEr: {cider}, Spice: {spice}, Polos: {polos_score}, Polos_dest: {polos_score_dest}"
        )
        wandb.log(
            {
                "Total Loss": total_loss_num / batch_num,
                "Evaluation/BLEU1": bleu_1,
                "Evaluation/BLEU2": bleu_2,
                "Evaluation/BLEU3": bleu_3,
                "Evaluation/BLEU4": bleu_4,
                "Evaluation/METEOR": meteor,
                "Evaluation/ROUGE": rouge,
                "Evaluation/CIDEr": cider,
                "Evaluation/Spice": spice,
                "Evaluation/Polos": polos_score,
            },
        )
        main_metrics = cider
        # polos_score + polos_score_dest
        if main_metrics > best_score:
            best_score = main_metrics
            best_model_path = os.path.join(
                cfg.model_path, f"model_epoch_{current_time}-third.pth"
            )
            torch.save(model.state_dict(), best_model_path)
