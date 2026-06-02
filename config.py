import argparse
import os
from types import SimpleNamespace

import hydra
import yaml
from omegaconf import DictConfig


def get_config():
    parser = argparse.ArgumentParser(description="Training Configuration")

    # mode
    parser.add_argument(
        "--mode",
        type=str,
        choices=[
            "first",
            "second",
            "third",
            "first-triple",
            "first_eval",
            "second_eval",
            "third_eval",
            "first_eval_triple",
        ],
        required=True,
    )

    # model
    parser.add_argument("--pretrained_model_path", type=str, default=None)
    parser.add_argument("--pretrained_second_model_path", type=str, default=None)
    parser.add_argument(
        "--llm_name", type=str, choices=["opt", "model2", "model3"], default="opt"
    )
    parser.add_argument(
        "--modality", type=str, choices=["all", "modality2", "modality3"], default="all"
    )
    parser.add_argument("--img_dim", type=int, default=512)
    parser.add_argument("--bert_dim", type=int, default=512)
    parser.add_argument(
        "--model_path", type=str, default="pretrained_models/best_model_stage1.pth"
    )

    parser.add_argument("--train_json_file", type=str, required=True)
    parser.add_argument("--eval_json_file", type=str, required=True)
    parser.add_argument("--root_dir", type=str, required=True)

    # train
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=0.00001)
    # parser.add_argument("--learning_rate", type=float, default=0.0000005)
    parser.add_argument("--clip_use", type=bool, default=False)
    parser.add_argument("--dino_use", type=bool, default=False)
    parser.add_argument("--llava_use", type=bool, default=False)
    parser.add_argument("--vit_use", type=bool, default=False)
    parser.add_argument("--detic_use", type=bool, default=False)
    parser.add_argument("--embeddings_use", type=bool, default=False)
    parser.add_argument("--region_low_use", type=bool, default=False)
    parser.add_argument("--wandb", type=bool, default=True)
    return parser.parse_args()


def deep_convert_dict_to_simple_namespace(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            obj[key] = deep_convert_dict_to_simple_namespace(value)
        return SimpleNamespace(**obj)
    elif isinstance(obj, list):
        return [deep_convert_dict_to_simple_namespace(item) for item in obj]
    else:
        return obj


@hydra.main(config_path="/", config_name="ltrrie_config")
def get_ltrrie_config(config_path: DictConfig):
    # 環境変数からDATA_ROOTの値を取得
    data_root = os.environ.get("DATA_ROOT", "/home/initial/SMI/LAVIS/metaData")

    # YAMLファイルを開いて内容を読み込む
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # ${oc.env:DATA_ROOT}を環境変数の値で置換
    config["dataset"]["hdf5_path"] = config["dataset"]["hdf5_path"].replace(
        "${oc.env:DATA_ROOT}", data_root
    )
    config["dataset"]["vocab_path"] = config["dataset"]["vocab_path"].replace(
        "${oc.env:DATA_ROOT}", data_root
    )

    # # 辞書をSimpleNamespaceに変換
    # config = deep_convert_dict_to_simple_namespace(config)

    return config
