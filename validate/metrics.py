import json
import os
import shutil

import numpy as np
import yaml
from scipy import stats
from tqdm import tqdm

from polos.metrics.regression_metrics import RegressionReport
from polos.models import download_model, load_checkpoint, model2download, str2model
from polos.trainer import TrainerConfig, build_trainer
from utils import *

from .dataset import *


def compute_polos_score(test_dataset, dataset_name, kendall_type):
    rep = RegressionReport(kendall_type)
    model = load_checkpoint("polos_models/reprod.ckpt")
    model.eval()
    data = []
    gt_scores = []
    for data_ in (pbar := tqdm(test_dataset)):
        # pbar.set_description("Prepare dataset ...")
        data.append(data_)

    _, sys_score = model.predict(data, cuda=True, batch_size=32)
    # 平均
    mean = np.mean(sys_score)

    return mean, sys_score
