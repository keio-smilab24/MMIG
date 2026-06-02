import json
import os
import pickle

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


class BLIP2Dataset(Dataset):
    def __init__(self, cfg, json_file, subset):
        self.cfg = cfg
        with open(json_file, "r") as f:
            json_data = json.load(f)
        # json_data = json_data[::100]
        self.data = json_data
        self.root_dir = cfg.root_dir
        self.subset = ""
        ROOT_DIR = os.getenv("ROOT_DIR")
        # FEATURE_ROOT = os.getenv("FEATURE_ROOT")
        FEATURE_ROOT = os.getenv("FEATURE_ROOT_MP3D")
        self.img_root = ROOT_DIR + "/"
        self.blip_root = FEATURE_ROOT + "/CLIP"
        self.dino_root = FEATURE_ROOT + "/dino"
        self.vit_root = FEATURE_ROOT + "/vit"
        self.llava_root = FEATURE_ROOT + "/LLava"
        self.detic_root = FEATURE_ROOT + "/detic"
        self.detic_roberta_root = FEATURE_ROOT + "/detic_objects"
        self.embeddings_root = FEATURE_ROOT + "/embeddings"
        
        # self.region_low_root = "/disc2/kapikei/GroundingDINO/gdino"

    def _load_feature(self, path):
        try:
            with open(path, "rb") as f:
                return torch.tensor(pickle.load(f))
        except pickle.UnpicklingError:  # pickleでの読み込みに失敗した場合
            try:
                return torch.tensor(np.load(path))
            except Exception as e:  # numpyでの読み込みも失敗した場合
                raise Exception(f"Failed to load feature from {path}: {e}")

    def __len__(self):
        return len(self.data)

    def extract_and_transform(self, filename):
        parts = filename.split("/")
        # new_filename = parts[-3] + "/" + parts[-1].replace(".jpg", ".npy")
        new_filename = (
            parts[-3] + "/" + parts[-2] + "/" + parts[-1].replace(".jpg", ".npy")
        )
        return new_filename

    def __getitem__(self, idx):
        item = self.data[idx]
        image_id = item.get("image_id", "")
        image_path = item.get("image", "")
        dest_image_path = item.get("destination_image_path", "")
        dest_image_id = item.get("destination_image_id", "")
        clip_feature = None
        clip_dest_feature = None
        dino_feature = None
        dino_dest_feature = None
        vit_feature = None
        vit_dest_feature = None
        llava_feature = None
        llava_dest_feature = None
        detic_feature = None
        detic_dest_feature = None
        detic_roberta_feature = None
        detic_dest_roberta_feature = None
        embeddings_feature = None
        embeddings_dest_feature = None
        region_low_feature = None
        region_low_dest_feature = None
        tar_embed_filename = self.extract_and_transform(image_path)
        dest_embed_filename = self.extract_and_transform(dest_image_path)
        # CLIP---------------------------------------------------------------------------------
        if self.cfg.clip_use:
            clip_feature_path = os.path.join(
                self.blip_root, self.subset, f"{image_id}.pkl"
            )
            clip_feature = self._load_feature(clip_feature_path)
            clip_feature = replace_invalid_values(clip_feature)

            clip_dest_feature_path = os.path.join(
                self.blip_root, self.subset, f"{dest_image_id}.pkl"
            )
            clip_dest_feature = self._load_feature(clip_dest_feature_path)
            clip_dest_feature = replace_invalid_values(clip_dest_feature)
            # clip_feature = torch.zeros_like(clip_feature)
            clip_dest_feature = torch.zeros_like(clip_dest_feature)
        # -------------------------------------------------------------------------------------
        # DINO---------------------------------------------------------------------------------
        if self.cfg.dino_use:
            dino_feature_path = os.path.join(
                self.dino_root, self.subset, f"{image_id}_features.pkl"
            )
            dino_feature = self._load_feature(dino_feature_path)
            dino_feature = replace_invalid_values(dino_feature)
            dino_dest_feature_path = os.path.join(
                self.dino_root, self.subset, f"{dest_image_id}_features.pkl"
            )
            dino_dest_feature = self._load_feature(dino_dest_feature_path)
            dino_dest_feature = replace_invalid_values(dino_dest_feature)
            # dino_feature = torch.zeros_like(dino_feature)
            dino_dest_feature = torch.zeros_like(dino_dest_feature)
        # -------------------------------------------------------------------------------------
        # ViT---------------------------------------------------------------------------------
        if self.cfg.vit_use:
            vit_feature_path = os.path.join(
                self.vit_root, self.subset, f"{image_id}_features.pkl"
            )
            vit_feature = self._load_feature(vit_feature_path)
            vit_feature = replace_invalid_values(vit_feature)
            vit_dest_feature_path = os.path.join(
                self.vit_root, self.subset, f"{dest_image_id}_features.pkl"
            )
            vit_dest_feature = self._load_feature(vit_dest_feature_path)
            vit_dest_feature = replace_invalid_values(vit_dest_feature)
            # vit_feature = torch.zeros_like(vit_feature)
            vit_dest_feature = torch.zeros_like(vit_dest_feature)
        # -------------------------------------------------------------------------------------
        # LLAVA---------------------------------------------------------------------------------
        if self.cfg.llava_use:
            llava_feature_path = os.path.join(
                self.llava_root, self.subset, f"{image_id}_llava_features.pkl"
            )
            llava_feature = self._load_feature(llava_feature_path)
            llava_feature = replace_invalid_values(llava_feature)
            llava_dest_feature_path = os.path.join(
                self.llava_root,
                self.subset,
                f"{dest_image_id}_llava_features.pkl",
            )
            llava_dest_feature = self._load_feature(llava_dest_feature_path)
            llava_dest_feature = replace_invalid_values(llava_dest_feature)
            # llava_feature = torch.zeros_like(llava_feature)
            llava_dest_feature = torch.zeros_like(llava_dest_feature)
        # -------------------------------------------------------------------------------------
        # DETIC---------------------------------------------------------------------------------
        if self.cfg.detic_use:
            detic_feature_path = os.path.join(
                self.detic_root, self.subset, f"target_{image_id}.pkl"
            )
            detic_feature = self._load_feature(detic_feature_path)
            detic_feature = replace_invalid_values(detic_feature)
            detic_dest_feature_path = os.path.join(
                self.detic_root, self.subset, f"dest_{dest_image_id}.pkl"
            )
            detic_dest_feature = self._load_feature(detic_dest_feature_path)
            detic_dest_feature = replace_invalid_values(detic_dest_feature)
            detic_roberta_feature_path = os.path.join(
                self.detic_roberta_root, self.subset, f"{image_id}_objects.pkl"
            )
            detic_roberta_feature = self._load_feature(detic_roberta_feature_path)
            detic_roberta_feature = replace_invalid_values(detic_roberta_feature)
            detic_dest_roberta_feature_path = os.path.join(
                self.detic_roberta_root,
                self.subset,
                f"{dest_image_id}_dest_objects.pkl",
            )
            detic_dest_roberta_feature = self._load_feature(
                detic_dest_roberta_feature_path
            )
            detic_dest_roberta_feature = replace_invalid_values(
                detic_dest_roberta_feature
            )

            # パディング処理
            max_length = 54
            detic_feature = torch.nn.functional.pad(
                detic_feature, (0, 0, 0, max_length - detic_feature.size(0))
            )
            detic_dest_feature = torch.nn.functional.pad(
                detic_dest_feature, (0, 0, 0, max_length - detic_dest_feature.size(0))
            )
            detic_roberta_feature = torch.nn.functional.pad(
                detic_roberta_feature,
                (0, 0, 0, max_length - detic_roberta_feature.size(0)),
            )
            detic_dest_roberta_feature = torch.nn.functional.pad(
                detic_dest_roberta_feature,
                (0, 0, 0, max_length - detic_dest_roberta_feature.size(0)),
            )
            # detic_feature = torch.zeros_like(detic_feature)
            # detic_roberta_feature = torch.zeros_like(detic_roberta_feature)
            detic_dest_feature = torch.zeros_like(detic_dest_feature)
            detic_dest_roberta_feature = torch.zeros_like(detic_dest_roberta_feature)
        # -------------------------------------------------------------------------------------
        # EMBEDDINGS---------------------------------------------------------------------------------
        if self.cfg.embeddings_use:
            embeddings_feature_path = os.path.join(
                self.embeddings_root, tar_embed_filename
            )
            embeddings_feature = self._load_feature(embeddings_feature_path)
            embeddings_feature = replace_invalid_values(embeddings_feature)
            embeddings_dest_feature_path = os.path.join(
                self.embeddings_root, dest_embed_filename
            )
            embeddings_dest_feature = self._load_feature(embeddings_dest_feature_path)
            embeddings_dest_feature = replace_invalid_values(embeddings_dest_feature)
            # embeddings_feature = torch.zeros_like(embeddings_feature)
            embeddings_dest_feature = torch.zeros_like(embeddings_dest_feature)
        # -------------------------------------------------------------------------------------
        # REGION---------------------------------------------------------------------------------
        if self.cfg.region_low_use:
            region_low_feature_path = os.path.join(
                self.region_low_root, self.subset, f"{image_id}_final_hs_features.pkl"
            )
            region_low_feature = self._load_feature(region_low_feature_path)
            region_low_feature = replace_invalid_values(region_low_feature)
            region_low_dest_feature_path = os.path.join(
                self.region_low_root,
                self.subset + "_dest",
                f"{dest_image_id}_final_hs_features.pkl",
            )
            region_low_dest_feature = self._load_feature(region_low_dest_feature_path)
            region_low_dest_feature = replace_invalid_values(region_low_dest_feature)
            # region_low_feature = torch.zeros_like(region_low_feature)
            region_low_dest_feature = torch.zeros_like(region_low_dest_feature)
        # -------------------------------------------------------------------------------------

        sample = {
            "image_path": image_path,
            "destination_image_path": dest_image_path,
            "caption": item["caption"],
            "clip_feature": clip_feature,
            "clip_dest_feature": clip_dest_feature,
            "dino_feature": dino_feature,
            "dino_dest_feature": dino_dest_feature,
            "vit_feature": vit_feature,
            "vit_dest_feature": vit_dest_feature,
            "llava_feature": llava_feature,
            "llava_dest_feature": llava_dest_feature,
            "detic_feature": detic_feature,
            "detic_dest_feature": detic_dest_feature,
            "detic_roberta_feature": detic_roberta_feature,
            "detic_dest_roberta_feature": detic_dest_roberta_feature,
            "embeddings_feature": embeddings_feature,
            "embeddings_dest_feature": embeddings_dest_feature,
            "region_low_feature": region_low_feature,
            "region_low_dest_feature": region_low_dest_feature,
        }
        return sample


def blip2_collate_fn(batch):
    batched_data = {}
    for key in batch[0]:
        items = [d[key] for d in batch]
        if all(isinstance(item, torch.Tensor) for item in items):
            batched_data[key] = torch.stack(items)
        else:
            batched_data[key] = items
    return batched_data


def replace_invalid_values(feature):
    feature[torch.isnan(feature)] = 0
    feature[torch.isinf(feature)] = 0
    return feature
