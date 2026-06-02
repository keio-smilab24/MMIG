from pycocoevalcap.spice.spice import Spice

from validate.polos import Polos

from .bleu import Bleu
from .cider import Cider
from .meteor import Meteor
from .rouge import Rouge
from .tokenizer import PTBTokenizer


def evaluate_polos_metrics(polos_res_file):
    polos = Polos()
    polos_scores, all_scores = polos.compute_score(polos_res_file)
    return polos_scores, all_scores


def evaluate_polos_metrics_direct(polos_data, polos):
    polos_scores, all_scores = polos.compute_score_direct(polos_data)
    return polos_scores, all_scores


def compute_scores(gts, gen, tar_polos_data, dest_polos_data, polos, spice):
    metrics = (Bleu(), Meteor(), Rouge(), Cider())
    all_score = {}
    all_scores = {}
    for metric in metrics:
        score, scores = metric.compute_score(gts, gen)
        all_score[str(metric)] = score
        all_scores[str(metric)] = scores
    score, scores = spice.compute_score(gts, gen)
    all_score["spice"] = score
    all_scores["spice"] = scores
    all_score["polos"], all_scores["polos"] = evaluate_polos_metrics_direct(
        tar_polos_data, polos
    )
    all_score["polos_dest"], all_scores["polos_dest"] = evaluate_polos_metrics_direct(
        dest_polos_data, polos
    )
    return all_score, all_scores
