import json
import os
import sys

import torch

# srcディレクトリをモジュール検索パスに追加
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.test import evaluate_caption_metrics, evaluate_polos_metrics_direct
from validate.polos import Polos


def first_eval(json_file_path, polos=None):
    os.makedirs("res", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # JSONファイルからデータを読み込む
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    hypotheses = {}
    references = {}
    caption_pairs = []
    image_paths = []
    destination_image_paths = []
    polos_pairs = []
    polos_pairs_dest = []
    idx = 0

    # 推論を行わず、JSONデータを使用して評価
    for item in data:
        generated_caption = item["content"]  # contentを生成されたキャプションとして使用
        actual_caption = item["caption"]  # captionをGTとして使用

        hypotheses[idx] = [generated_caption]
        references[idx] = [actual_caption]
        caption_pairs.append(
            {"generated": generated_caption, "refference": actual_caption}
        )
        polos_pairs.append(
            {
                "imgid": item["image"],
                "refs": [actual_caption],
                "mt": generated_caption,
            }
        )
        polos_pairs_dest.append(
            {
                "imgid": item["destination_image_path"],
                "refs": [actual_caption],
                "mt": generated_caption,
            }
        )
        image_paths.append(item["image"])
        destination_image_paths.append(item["destination_image_path"])
        idx += 1

    scores, all_scores = evaluate_caption_metrics(hypotheses, references)
    polos_scores, all_polos_score = evaluate_polos_metrics_direct(polos_pairs, polos)
    polos_scores_dest, all_polos_score_dest = evaluate_polos_metrics_direct(
        polos_pairs_dest, polos
    )
    return scores, polos_scores, polos_scores_dest


# 関数の呼び出し例
if __name__ == "__main__":
    json_file_path = "src/dense.json"
    polos = Polos()
    scores, polos_scores, polos_scores_dest = first_eval(json_file_path, polos)
    print("Scores:", scores)
    print("Polos Scores:", polos_scores)
    print("Polos Scores Dest:", polos_scores_dest)
