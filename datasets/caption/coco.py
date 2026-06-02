# ------------------------------------------------------------------------
# Modified from Meshed Memory Transformer
# https://github.com/aimagelab/meshed-memory-transformer
# ------------------------------------------------------------------------
import json
import os

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO as pyCOCO
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler
from tqdm import tqdm

from engine.utils import nested_tensor_from_tensor_list

from .example import Example
from .field import ImageField, TextField
from .transforms import *
from .transforms import get_transform
from .transforms.utils import MinMaxResize

OVERFIT_SIZE = 64

DATASET_DIVIDE_SIZE = 1


class DictionaryCollator:
    def __init__(self, img_field, device="cpu"):
        self.img_field = img_field
        self.device = device

    def __call__(self, batch):
        tar_imgs = [item[0] for item in batch]
        dest_imgs = [item[1] for item in batch]
        captions = [item[2] for item in batch]
        image_ids = [item[3] for item in batch]
        tar_image_paths = [item[4] for item in batch]
        dest_image_paths = [item[5] for item in batch]
        outputs = {}
        if self.img_field.use_hdf5_feat:
            tar_samples = {}
            dest_samples = {}
            if self.img_field.use_gri_feat:
                tar_samples["gri_feat"] = torch.stack(
                    [im["gri_feat"] for im in tar_imgs]
                ).to(self.device)
                tar_samples["gri_mask"] = torch.stack(
                    [im["gri_mask"] for im in tar_imgs]
                ).to(self.device)
                dest_samples["gri_feat"] = torch.stack(
                    [im["gri_feat"] for im in dest_imgs]
                ).to(self.device)
                dest_samples["gri_mask"] = torch.stack(
                    [im["gri_mask"] for im in dest_imgs]
                ).to(self.device)
            if self.img_field.use_reg_feat:
                tar_samples["reg_feat"] = torch.stack(
                    [im["reg_feat"] for im in tar_imgs]
                ).to(self.device)
                tar_samples["reg_mask"] = torch.stack(
                    [im["reg_mask"] for im in tar_imgs]
                ).to(self.device)
                dest_samples["reg_feat"] = torch.stack(
                    [im["reg_feat"] for im in dest_imgs]
                ).to(self.device)
                dest_samples["reg_mask"] = torch.stack(
                    [im["reg_mask"] for im in dest_imgs]
                ).to(self.device)
            outputs["tar_samples"] = tar_samples
            outputs["dest_samples"] = dest_samples
        else:

            outputs["tar_samples"] = nested_tensor_from_tensor_list(tar_imgs).to(
                self.device
            )
            outputs["dest_samples"] = nested_tensor_from_tensor_list(dest_imgs).to(
                self.device
            )

        outputs["captions"] = captions
        outputs["image_id"] = image_ids
        outputs["tar_img_path"] = tar_image_paths
        outputs["dest_img_path"] = dest_image_paths
        return outputs


class PairedCollator(DictionaryCollator):

    def __init__(
        self, img_field, device="cpu", max_len=54, pad_idx=1, bos_idx=2, eos_idx=3
    ):
        super().__init__(img_field, device)
        self.max_len = max_len
        self.pad_idx = pad_idx
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx

    def __call__(self, batch):
        b = super().__call__(batch)

        # truncate
        captions = [c[: self.max_len] for c in b["captions"]]
        max_len = max([len(c) for c in b["captions"]])

        padded = []
        for c in captions:
            caption = (
                [self.bos_idx]
                + c
                + [self.eos_idx]
                + [self.pad_idx] * (max_len - len(c))
            )
            padded.append(caption)

        padded = [torch.Tensor(caption).long() for caption in padded]
        padded = pad_sequence(padded, batch_first=True).to(self.device)

        b["captions"] = padded
        return b


class CPairedDataset:

    def __init__(self, examples, image_field, overfit=False):
        self.examples = examples
        self.image_field = image_field
        self.overfit = overfit

    def __getitem__(self, idx):
        scaled_idx = idx * DATASET_DIVIDE_SIZE
        example = self.examples[idx]
        tar_img_path, dest_img_path, caption, image_id = (
            example.tar_image,
            example.dest_image,
            example.tokens,
            example.image_id,
        )
        tar_img = self.image_field.preprocess(tar_img_path)
        dest_img = self.image_field.preprocess(dest_img_path)
        return tar_img, dest_img, caption, image_id, tar_img_path, dest_img_path

    def __len__(self):
        if self.overfit:
            return min(OVERFIT_SIZE, len(self.examples) // DATASET_DIVIDE_SIZE)
        return len(self.examples) // DATASET_DIVIDE_SIZE


class TestCollator:

    def __init__(self, device="cpu"):
        self.device = device

    def __call__(self, batch):
        imgs = [item[0] for item in batch]
        image_ids = [item[1] for item in batch]

        outputs = {}
        outputs["tar_samples"] = nested_tensor_from_tensor_list(tar_imgs).to(
            self.device
        )
        outputs["dest_samples"] = nested_tensor_from_tensor_list(dest_imgs).to(
            self.device
        )
        outputs["captions"] = captions
        outputs["image_id"] = image_ids
        outputs["tar_img_path"] = tar_image_paths
        outputs["dest_img_path"] = dest_image_paths
        return outputs


class TestDataset:

    def __init__(
        self, root, anno_file, transform=None, overfit=False, from_idx=0, to_idx=-1
    ):
        annotations = json.load(open(anno_file))["images"]
        total_images = len(annotations)
        print("Total images:", total_images)
        print(f"from idx: {from_idx} to idx: {to_idx}")

        if to_idx >= total_images - 1 or to_idx == -1:
            self.annotations = annotations[from_idx:]
        else:
            self.annotations = annotations[from_idx:to_idx]

        self.root = root
        self.transform = transform
        if self.transform is None:
            self.transform = Compose(
                [MinMaxResize((384, 640)), ToTensor(), normalize()]
            )

    def __getitem__(self, idx):
        item = self.annotations[idx]
        tar_img_path = os.path.join(self.root, item["target_file_name"])
        dest_img_path = os.path.join(self.root, item["destination_file_name"])
        img_id = item["id"]
        tar_img = Image.open(tar_img_path).convert("RGB")
        dest_img = Image.open(dest_img_path).convert("RGB")
        if self.transform is not None:
            tar_img = self.transform(tar_img)
            dest_img = self.transform(dest_img)

        return tar_img, dest_img, caption, image_id, tar_img_path, dest_img_path

    def __len__(self):
        return len(self.annotations)


class CDictionaryDataset:

    def __init__(self, examples, image_field, overfit=False):
        self.overfit = overfit
        self.image_field = image_field
        self.img2captions = {}
        self.img2image_id = {}
        self.tar_img_paths = []
        self.dest_img_paths = []
        for example in examples:
            self.img2captions.setdefault(example.tar_image, []).append(example.text)
            self.img2captions.setdefault(example.dest_image, []).append(example.text)
            self.img2image_id[example.tar_image] = example.image_id
            self.img2image_id[example.dest_image] = example.image_id
            self.tar_img_paths.append(example.tar_image)
            self.dest_img_paths.append(example.dest_image)

    def __getitem__(self, idx):
        tar_img_path = self.tar_img_paths[idx]
        dest_img_path = self.dest_img_paths[idx]
        image_id = self.img2image_id[tar_img_path]
        captions = self.img2captions[tar_img_path]
        tar_img = self.image_field.preprocess(tar_img_path)
        dest_img = self.image_field.preprocess(dest_img_path)
        return tar_img, dest_img, captions, image_id, tar_img_path, dest_img_path

    def __len__(self):
        if self.overfit:
            return min(OVERFIT_SIZE, len(self.tar_img_paths) // DATASET_DIVIDE_SIZE)
        return len(self.tar_img_paths) // DATASET_DIVIDE_SIZE


class COCO(CPairedDataset):

    def __init__(
        self,
        image_field,
        text_field,
        img_root,
        ann_root,
        use_restval=True,
        cut_validation=False,
        overfit=False,
        **kwargs,
    ):
        self.image_field = image_field
        self.text_field = text_field
        self.overfit = overfit

        roots = {}
        roots["train"] = {
            "img": os.path.join(img_root, ""),
            "cap": os.path.join(ann_root, "tardest_train_data_grit.json"),
        }
        roots["valid"] = {
            "img": os.path.join(img_root, ""),
            "cap": os.path.join(ann_root, "tardest_validation_data_grit.json"),
        }
        roots["test"] = {
            "img": os.path.join(img_root, ""),
            "cap": os.path.join(ann_root, "tardest_test_data_grit.json"),
        }
        roots["trainrestval"] = {
            "img": (roots["train"]["img"], roots["valid"]["img"]),
            "cap": (roots["train"]["cap"], roots["valid"]["cap"]),
        }

        if ann_root is not None:
            ids = {}
            ids["train"] = np.load(os.path.join(ann_root, "ltrrie_train_ids.npy"))
            ids["valid"] = np.load(os.path.join(ann_root, "ltrrie_val_ids.npy"))
            if cut_validation:
                ids["valid"] = ids["valid"][:5000]
            ids["test"] = np.load(os.path.join(ann_root, "ltrrie_test_ids.npy"))
            # ids["trainrestval"] = (
            #     ids["train"],
            #     np.load(os.path.join(ann_root, "coco_restval_ids.npy")),
            # )

            # if use_restval:
            #     roots["train"] = roots["trainrestval"]
            #     ids["train"] = ids["trainrestval"]
        else:
            ids = None

        self.train_examples, self.valid_examples, self.test_examples = self.get_samples(
            roots, ids
        )

    def split_examples(self):
        return {
            "train": self.train_examples,
            "valid": self.valid_examples,
            "test": self.test_examples,
        }

    def splits(self):
        train_split = CPairedDataset(
            self.train_examples, self.image_field, self.text_field, overfit=self.overfit
        )
        valid_split = CPairedDataset(
            self.valid_examples, self.image_field, self.text_field, overfit=self.overfit
        )
        test_split = CPairedDataset(
            self.test_examples, self.image_field, self.text_field, overfit=self.overfit
        )
        return train_split, valid_split, test_split

    def get_samples(self, roots, ids_dataset=None):
        train_samples = []
        valid_samples = []
        test_samples = []
        heights = []
        widths = []

        splits = ["valid", "test"] if self.overfit else ["train", "valid", "test"]
        for split in splits:
            if isinstance(roots[split]["cap"], tuple):
                coco_dataset = (
                    pyCOCO(roots[split]["cap"][0]),
                    pyCOCO(roots[split]["cap"][1]),
                )
                root = roots[split]["img"]
            else:
                coco_dataset = (pyCOCO(roots[split]["cap"]),)
                root = (roots[split]["img"],)

            if ids_dataset is None:
                ids = list(coco_dataset.anns.keys())
            else:
                ids = ids_dataset[split]

            if isinstance(ids, tuple):
                bp = len(ids[0])
                ids = list(ids[0]) + list(ids[1])
            else:
                bp = len(ids)
            for index in tqdm(range(len(ids))):
                if index < bp:
                    coco = coco_dataset[0]
                    img_root = root[0]
                else:
                    coco = coco_dataset[1]
                    img_root = root[1]

                ann_id = ids[index]

                caption = coco.anns[ann_id]["caption"]
                img_id = coco.anns[ann_id]["image_id"]

                tar_filename = coco.loadImgs(img_id)[0]["target_file_name"]
                dest_filename = coco.loadImgs(img_id)[0]["destination_file_name"]
                example = Example.fromdict(
                    {
                        "image_id": img_id,
                        "tar_image": os.path.join(img_root, tar_filename),
                        "dest_image": os.path.join(img_root, dest_filename),
                        "text": caption,
                        "tokens": [
                            self.text_field.vocab.stoi[w]
                            for w in self.text_field.preprocess(caption)
                        ],
                    }
                )

                if split == "train":
                    train_samples.append(example)
                elif split == "valid":
                    valid_samples.append(example)
                elif split == "test":
                    test_samples.append(example)
        if self.overfit:
            train_samples = valid_samples
        return train_samples, valid_samples, test_samples


def build_coco_dataloaders(config=None, mode="freezing", device="cpu"):
    overfit = config.dataset.overfit
    transform = get_transform(config.dataset.transform_cfg)

    text_field = TextField(vocab_path=config.dataset.vocab_path)
    valid_field = ImageField(transform=transform["valid"], **config.dataset)
    train_field = ImageField(transform=transform["train"], **config.dataset)
    examples = COCO(None, text_field, **config.dataset).split_examples()
    if mode == "freezing" and config.optimizer.freezing_xe_epochs > 0:
        valid_field.init_hdf5_feat()
        train_field.init_hdf5_feat()

    if mode == "finetune":
        valid_field.use_hdf5_feat = False
        train_field.use_hdf5_feat = False

    datasets = {
        "train": CPairedDataset(examples["train"], train_field, overfit=overfit),
        "valid": CPairedDataset(examples["valid"], valid_field, overfit=overfit),
        "train_dict": CDictionaryDataset(
            examples["train"], train_field, overfit=overfit
        ),
        "valid_dict": CDictionaryDataset(
            examples["valid"], valid_field, overfit=overfit
        ),
        "test_dict": CDictionaryDataset(examples["test"], valid_field, overfit=overfit),
    }

    collators = {
        "train": PairedCollator(train_field, device=device),
        "valid": PairedCollator(valid_field, device=device),
        "train_dict": DictionaryCollator(train_field, device=device),
        "valid_dict": DictionaryCollator(valid_field, device=device),
        "test_dict": DictionaryCollator(valid_field, device=device),
    }

    batch_size = (
        config.optimizer.batch_size * 4
        if mode == "freezing"
        else config.optimizer.batch_size
    )
    sc_batch_size = (
        config.optimizer.batch_size
        if mode == "freezing"
        else config.optimizer.batch_size // 4
    )

    dataloaders = {}
    # test and valid
    dataloaders["valid_dict"] = DataLoader(
        datasets["valid_dict"],
        batch_size=max(1, sc_batch_size * 2),
        num_workers=config.optimizer.num_workers,
        collate_fn=collators["valid_dict"],
    )
    dataloaders["test_dict"] = DataLoader(
        datasets["test_dict"],
        batch_size=max(1, sc_batch_size * 2),
        num_workers=config.optimizer.num_workers,
        collate_fn=collators["test_dict"],
    )

    if getattr(config.exp, "eval", False):
        return dataloaders

    samplers = {
        "train": DistributedSampler(datasets["train"], shuffle=True),
        "valid": DistributedSampler(datasets["valid"], shuffle=False),
        "train_dict": DistributedSampler(datasets["train_dict"], shuffle=True),
    }
    batch_train_sampler = BatchSampler(samplers["train"], batch_size, drop_last=True)
    batch_train_dict_sampler = BatchSampler(
        samplers["train_dict"], max(2, sc_batch_size), drop_last=True
    )

    dataloaders["train"] = DataLoader(
        datasets["train"],
        batch_sampler=batch_train_sampler,
        collate_fn=collators["train"],
        num_workers=config.optimizer.num_workers,
    )
    dataloaders["valid"] = DataLoader(
        datasets["valid"],
        batch_size=batch_size,
        sampler=samplers["valid"],
        collate_fn=collators["valid"],
        num_workers=config.optimizer.num_workers,
    )
    dataloaders["train_dict"] = DataLoader(
        datasets["train_dict"],
        batch_sampler=batch_train_dict_sampler,
        collate_fn=collators["train_dict"],
        num_workers=config.optimizer.num_workers,
    )
    return dataloaders, samplers


def build_test_dataloaders(config=None, device="cpu", from_idx=0, to_idx=-1):
    datasets = {
        "test": TestDataset(
            root=os.path.join(os.environ["DATA_ROOT"], "test2014"),
            anno_file=os.path.join(
                os.environ["DATA_ROOT"], "annotations/image_info_test2014.json"
            ),
            from_idx=from_idx,
            to_idx=to_idx,
        ),
        "valid": TestDataset(
            root=os.path.join(os.environ["DATA_ROOT"], "val2014"),
            anno_file=os.path.join(
                os.environ["DATA_ROOT"], "annotations/captions_val2014.json"
            ),
            from_idx=from_idx,
            to_idx=to_idx,
        ),
    }
    collator = TestCollator(device=device)
    sc_batch_size = config.optimizer.batch_size

    dataloaders = {}
    # test and valid
    dataloaders["test"] = DataLoader(
        datasets["test"],
        batch_size=16,  # max(2, sc_batch_size),
        num_workers=4,  # config.optimizer.num_workers,
        collate_fn=collator,
    )
    dataloaders["valid"] = DataLoader(
        datasets["valid"],
        batch_size=16,  # max(2, sc_batch_size),
        num_workers=4,  # config.optimizer.num_workers,
        collate_fn=collator,
    )
    return dataloaders
