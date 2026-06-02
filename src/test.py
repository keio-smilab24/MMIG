import csv
import os
from datetime import datetime

import nltk
import torch
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.spice.spice import Spice
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb

# from datasets.blip_dataloader import BLIP2Dataset, blip2_collate_fn
from datasets.blip_dataloader import BLIP2Dataset, blip2_collate_fn
from models.blip2_qformer import AVBlip2
from validate.polos import Polos

# nltk.download("wordnet")


def save_results_to_csv(
    tar_data_result,
    dest_data_result,
    polos_scores,
    polos_dest_scores,
    filename="results.csv",
):
    with open(filename, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "tar_imgid",
            "dest_imgid",
            "refs",
            "mt",
            "polos_tar_score",
            "polos_dest_score",
            "polos_mean_score",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for tar, dest, score, dest_score in zip(
            tar_data_result,
            dest_data_result,
            polos_scores,
            polos_dest_scores,
        ):
            writer.writerow(
                {
                    "tar_imgid": tar["imgid"],
                    "dest_imgid": dest["imgid"],
                    "refs": " | ".join(tar["refs"]),  # refsはリストなので、文字列に変換
                    "mt": tar["mt"],  # mtは同じなので、tarから取得
                    "polos_tar_score": score,  # polosのスコアを追加
                    "polos_dest_score": dest_score,
                    "polos_mean_score": (score + dest_score) / 2,
                }
            )


def evaluate_polos_metrics_direct(polos_data, polos):
    polos_scores, all_scores = polos.compute_score_direct(polos_data)
    return polos_scores, all_scores


def evaluate_polos_metrics(polos_res_file):
    polos = Polos()
    polos_scores = polos.compute_score(polos_res_file)
    return polos_scores


def evaluate_spice_metrics(hypotheses, references):
    scorers = [
        (Cider(), "cider"),
        # (Spice(), "spice"),
    ]

    final_scores = {}
    final_all_scores = {}
    for scorer, method in scorers:
        score, all_scores = scorer.compute_score(references, hypotheses)
        if type(method) == list:
            for sc, m, all_sc in zip(score, method, all_scores):
                final_scores[m] = sc
                final_all_scores[m] = all_sc
        else:
            final_scores[method] = score
            final_all_scores[method] = all_scores

    return final_scores, final_all_scores


def evaluate_caption_metrics(hypotheses, references):
    scorers = [
        (Bleu(4), ["bleu_1", "bleu_2", "bleu_3", "bleu_4"]),
        (Meteor(), "meteor"),
        (Rouge(), "rouge_l"),
        (Cider(), "cider"),
        (Spice(), "spice"),
    ]
    tokenizer = PTBTokenizer()
    hypotheses_cider = {idx: [{"caption": cap[0]}] for idx, cap in hypotheses.items()}
    references_cider = {idx: [{"caption": cap[0]}] for idx, cap in references.items()}
    tokenizer = PTBTokenizer()
    hypotheses_cider = tokenizer.tokenize(hypotheses_cider)
    references_cider = tokenizer.tokenize(references_cider)
    final_scores = {}
    final_all_scores = {}
    for scorer, method in scorers:
        if isinstance(scorer, Spice):
            scorer.spice_cmd = ["java", "-jar", "-Xmx16G", "spice-1.0.jar"]
        if isinstance(scorer, Cider):
            score, all_scores = scorer.compute_score(references_cider, hypotheses_cider)
        else:
            score, all_scores = scorer.compute_score(references, hypotheses)
        if type(method) == list:
            for sc, m, all_sc in zip(score, method, all_scores):
                final_scores[m] = sc
                final_all_scores[m] = all_sc
        else:
            final_scores[method] = score
            final_all_scores[method] = all_scores
    return final_scores, final_all_scores


def first_eval(cfg, model, epoch=None, polos=None, losswriter=None):
    os.makedirs("res", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dataset = BLIP2Dataset(cfg, cfg.eval_json_file, subset="test")
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=blip2_collate_fn,
    )
    model.eval()
    hypotheses = {}
    references = {}
    caption_pairs = []
    image_paths = []
    destination_image_paths = []
    polos_pairs = []
    polos_pairs_dest = []
    idx = 0

    with torch.no_grad():
        for batch in tqdm(eval_loader):
            outputs = model.generate(batch)
            for b in range(len(outputs)):
                generated_caption = outputs[b]
                actual_caption = batch["caption"][b]

                hypotheses[idx] = [generated_caption]
                references[idx] = [actual_caption]
                caption_pairs.append(
                    {"generated": generated_caption, "refference": actual_caption}
                )
                polos_pairs.append(
                    {
                        "imgid": batch["image_path"][b],
                        "refs": [actual_caption],
                        "mt": generated_caption,
                    }
                )
                polos_pairs_dest.append(
                    {
                        "imgid": batch["destination_image_path"][b],
                        "refs": [actual_caption],
                        "mt": generated_caption,
                    }
                )
                image_paths.append(batch["image_path"][b])
                destination_image_paths.append(batch["destination_image_path"][b])
                idx += 1

        for batch_idx, batch in tqdm(enumerate(eval_loader), total=len(eval_loader)):
            total_loss, loss_itc, loss_itm, loss_lm = model.first(
                batch, batch["caption"]
            )
            if epoch and losswriter:
                losswriter.add_scalar(
                    "Eval Total Loss",
                    total_loss.item(),
                    epoch * len(eval_loader) + batch_idx,
                )
                losswriter.add_scalar(
                    "Eval Loss_itc",
                    loss_itc.item(),
                    epoch * len(eval_loader) + batch_idx,
                )
                losswriter.add_scalar(
                    "Eval Loss_itm",
                    loss_itm.item(),
                    epoch * len(eval_loader) + batch_idx,
                )
                losswriter.add_scalar(
                    "Eval Loss_lm", loss_lm.item(), epoch * len(eval_loader) + batch_idx
                )

    scores, all_scores = evaluate_caption_metrics(hypotheses, references)
    polos_scores, all_polos_score = evaluate_polos_metrics_direct(polos_pairs, polos)
    polos_scores_dest, all_polos_score_dest = evaluate_polos_metrics_direct(
        polos_pairs_dest, polos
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
    # writer.add_scalar("Evaluation/BLEU1", bleu_1, epoch)
    # writer.add_scalar("Evaluation/BLEU2", bleu_2, epoch)
    # writer.add_scalar("Evaluation/BLEU3", bleu_3, epoch)
    # writer.add_scalar("Evaluation/BLEU4", bleu_4, epoch)
    # writer.add_scalar("Evaluation/METEOR", meteor, epoch)
    # writer.add_scalar("Evaluation/ROUGE", rouge, epoch)
    # writer.add_scalar("Evaluation/CIDEr", cider, epoch)
    # writer.add_scalar("Evaluation/Spice", spice, epoch)
    wandb.log(
        {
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
    )
    return scores, polos_scores, polos_scores_dest


def first_eval_triple(cfg, model, epoch=None, polos=None, losswriter=None):
    os.makedirs("res", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dataset = BLIP2Dataset(cfg, cfg.eval_json_file, subset="test")
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=blip2_collate_fn,
    )
    model.eval()
    hypotheses = {}
    references = {}
    caption_pairs = []
    image_paths = []
    destination_image_paths = []
    polos_pairs = []
    polos_pairs_dest = []
    idx = 0

    with torch.no_grad():
        for batch in tqdm(eval_loader):
            outputs = model.generate_triple(batch)
            outputs = outputs
            for b in range(len(outputs)):
                generated_caption = outputs[b]
                actual_caption = batch["caption"][b]

                hypotheses[idx] = [generated_caption]
                # closed test
                # hypotheses[idx] = [actual_caption]
                references[idx] = [actual_caption]
                caption_pairs.append(
                    {"generated": generated_caption, "refference": actual_caption}
                )
                polos_pairs.append(
                    {
                        "imgid": batch["image_path"][b],
                        "refs": [actual_caption],
                        "mt": generated_caption,
                    }
                )
                polos_pairs_dest.append(
                    {
                        "imgid": batch["destination_image_path"][b],
                        "refs": [actual_caption],
                        "mt": generated_caption,
                    }
                )
                image_paths.append(batch["image_path"][b])
                destination_image_paths.append(batch["destination_image_path"][b])
                idx += 1

        for batch_idx, batch in tqdm(enumerate(eval_loader), total=len(eval_loader)):
            total_loss, loss_itc, loss_itm, loss_lm = model.first(
                batch, batch["caption"]
            )
            if epoch and losswriter:
                losswriter.add_scalar(
                    "Eval Total Loss",
                    total_loss.item(),
                    epoch * len(eval_loader) + batch_idx,
                )
                losswriter.add_scalar(
                    "Eval Loss_itc",
                    loss_itc.item(),
                    epoch * len(eval_loader) + batch_idx,
                )
                losswriter.add_scalar(
                    "Eval Loss_itm",
                    loss_itm.item(),
                    epoch * len(eval_loader) + batch_idx,
                )
                losswriter.add_scalar(
                    "Eval Loss_lm", loss_lm.item(), epoch * len(eval_loader) + batch_idx
                )

    now = datetime.now()
    time_string = now.strftime("%Y-%m-%d %H:%M:%S")
    res_file = f"res/caption_pairs_{time_string}_first.csv"
    polos_res_file = f"res/polos_{time_string}_first.csv"
    with open(res_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["generated", "refference"])
        writer.writeheader()
        writer.writerows(caption_pairs)
    with open(polos_res_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["imgid", "refs", "mt"])
        writer.writeheader()
        for idx, pair in enumerate(caption_pairs):
            writer.writerow(
                {
                    "imgid": image_paths[idx],  # imagesリストの中身をimgidに設定
                    "refs": [pair["refference"]],
                    "mt": pair["generated"],
                }
            )

    scores, all_scores = evaluate_caption_metrics(hypotheses, references)
    # polos_scores = evaluate_polos_metrics(polos_res_file)
    polos_scores, all_polos_score = evaluate_polos_metrics_direct(polos_pairs, polos)
    polos_scores_dest, all_polos_score_dest = evaluate_polos_metrics_direct(
        polos_pairs_dest, polos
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
    wandb.log(
        {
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
    )
    return scores, polos_scores, polos_scores_dest


def second_eval(cfg, model, epoch=None, polos=None, losswriter=None):
    os.makedirs("res", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    eval_dataset = BLIP2Dataset(cfg, cfg.eval_json_file, subset="test")
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=blip2_collate_fn,
    )
    model.eval()
    hypotheses = {}
    references = {}
    caption_pairs = []
    image_paths = []
    polos_pairs = []
    polos_pairs_dest = []
    idx = 0

    with torch.no_grad():
        for batch in tqdm(eval_loader):
            outputs, logits = model.generate(batch)
            outputs = outputs
            for b in range(len(outputs)):
                generated_caption = outputs[b]
                actual_caption = batch["caption"][b]

                hypotheses[idx] = [generated_caption]
                # closed test
                # hypotheses[idx] = [actual_caption]
                references[idx] = [actual_caption]
                caption_pairs.append(
                    {"generated": generated_caption, "refference": actual_caption}
                )
                polos_pairs.append(
                    {
                        "imgid": batch["image_path"][b],
                        "refs": [actual_caption],
                        "mt": generated_caption,
                    }
                )
                polos_pairs_dest.append(
                    {
                        "imgid": batch["destination_image_path"][b],
                        "refs": [actual_caption],
                        "mt": generated_caption,
                    }
                )
                image_paths.append(batch["image_path"][b])
                idx += 1

        for batch_idx, batch in tqdm(enumerate(eval_loader), total=len(eval_loader)):
            total_loss = model.second(batch, batch["caption"])
            if epoch and losswriter:
                losswriter.add_scalar(
                    "Eval Total Loss",
                    total_loss.item(),
                    epoch * len(eval_loader) + batch_idx,
                )

    now = datetime.now()
    time_string = now.strftime("%Y-%m-%d %H:%M:%S")
    res_file = f"res/caption_pairs_{time_string}_second.csv"
    polos_res_file = f"res/polos_{time_string}_second.csv"
    with open(res_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["generated", "refference"])
        writer.writeheader()
        writer.writerows(caption_pairs)
    with open(polos_res_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["imgid", "refs", "mt"])
        writer.writeheader()
        for idx, pair in enumerate(caption_pairs):
            writer.writerow(
                {
                    "imgid": image_paths[idx],  # imagesリストの中身をimgidに設定
                    "refs": [pair["refference"]],
                    "mt": pair["generated"],
                }
            )
    scores, all_scores = evaluate_caption_metrics(hypotheses, references)
    # polos_scores = evaluate_polos_metrics(polos_res_file)
    polos_scores, all_polos_score = evaluate_polos_metrics_direct(polos_pairs, polos)
    polos_scores_dest, all_polos_score_dest = evaluate_polos_metrics_direct(
        polos_pairs_dest, polos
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
        f"Evaluation Score of epoch {epoch}: BLEU4: {bleu_4}, METEOR: {meteor}, ROUGE: {rouge}, CIDEr: {cider}, SPICE: {spice},Polos: {polos_scores}, Polos_dest: {polos_scores_dest}"
    )

    print("--------------------")
    time_string = now.strftime("%Y-%m-%d %H:%M:%S")
    save_results_to_csv(
        polos_pairs,
        polos_pairs_dest,
        all_polos_score,
        all_polos_score_dest,
        f"res/polos_{time_string}_second_with_score.csv",
    )
    save_results_to_csv(
        polos_pairs,
        polos_pairs_dest,
        all_scores["cider"],
        all_polos_score,
        f"res/polos_{time_string}_second_with_others.csv",
    )
    print("--------------------")
    wandb.log(
        {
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
    )
    return scores, polos_scores, polos_scores_dest


def third_eval(cfg, model, epoch=None, polos=None, reward_baseline=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dataset = BLIP2Dataset(cfg, cfg.eval_json_file, subset="test")
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=blip2_collate_fn,
    )
    model.eval()
    hypotheses = {}
    references = {}
    caption_pairs = []
    polos_pairs = []
    polos_pairs_dest = []
    image_paths = []
    destination_image_paths = []
    idx = 0

    with torch.no_grad():
        for batch in tqdm(eval_loader):
            outputs, logits = model.generate(batch)
            for b in range(len(outputs)):
                generated_caption = outputs[b // 5]
                actual_caption = batch["caption"][b]

                hypotheses[idx] = [generated_caption]
                references[idx] = [actual_caption]
                caption_pairs.append(
                    {"generated": generated_caption, "refference": actual_caption}
                )
                polos_pairs.append(
                    {
                        "imgid": batch["image_path"][b],
                        "refs": [actual_caption],
                        "mt": generated_caption,
                    }
                )
                polos_pairs_dest.append(
                    {
                        "imgid": batch["destination_image_path"][b],
                        "refs": [actual_caption],
                        "mt": generated_caption,
                    }
                )
                image_paths.append(batch["image_path"][b])
                destination_image_paths.append(batch["destination_image_path"][b])
                idx += 1
    now = datetime.now()
    time_string = now.strftime("%Y-%m-%d %H:%M:%S")
    res_file = f"res/caption_pairs_{time_string}third.csv"
    polos_res_file = f"res/polos_{time_string}third.csv"
    with open(res_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["generated", "refference"])
        writer.writeheader()
        writer.writerows(caption_pairs)
    with open(polos_res_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["imgid", "refs", "mt"])
        writer.writeheader()
        for idx, pair in enumerate(caption_pairs):
            writer.writerow(
                {
                    "imgid": image_paths[idx],
                    "refs": [pair["refference"]],
                    "mt": pair["generated"],
                }
            )
    scores, all_scores = evaluate_caption_metrics(hypotheses, references)
    polos_scores, all_polos_score = evaluate_polos_metrics_direct(polos_pairs, polos)
    polos_scores_dest, all_polos_score_dest = evaluate_polos_metrics_direct(
        polos_pairs_dest, polos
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
    wandb.log(
        {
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
    )
    return scores, polos_scores, polos_scores_dest
