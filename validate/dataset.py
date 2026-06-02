import itertools

import pandas as pd

from polos.models.model_base import CVPRDataset


def get_dataset(path):
    df = pd.read_csv(path)
    df = df[["mt", "refs", "imgid"]]
    refs_list = []
    for refs in df["refs"]:
        refs = eval(refs)
        refs_list.append(refs)

    df["refs"] = refs_list
    df["mt"] = df["mt"].astype(str)
    df["imgid"] = df["imgid"].astype(str)
    test_dataset = df.to_dict("records")
    test_dataset = CVPRDataset(test_dataset, "")
    return test_dataset


def get_dataset_from_data(data_result):
    # data_resultは辞書のリストで、各辞書は{"imgid": ..., "refs": ..., "mt": ...}の形式
    df = pd.DataFrame(data_result)
    refs_list = []
    for refs in df["refs"]:
        # refsの値を直接リストに追加
        refs_list.append(refs)

    df["refs"] = refs_list
    df["mt"] = df["mt"].astype(str)
    df["imgid"] = df["imgid"].astype(str)
    test_dataset = df.to_dict("records")
    test_dataset = CVPRDataset(test_dataset, "data_en/polaris/images")
    return test_dataset


# def get_dataset(path, permute=False):
#     dataset_list = []
#     if permute:
#         df = pd.read_csv(path)
#         df = df[["mt","refs","score", "imgid"]]
#         min_len = 1e18
#         for refs in df["refs"]:
#             refs = eval(refs)
#             min_len = min(len(refs), min_len)
#         idxs = list(range(min_len))
#         idx_list = itertools.permutations(idxs, 2)
#     else:
#         idx_list = [(0, 1)]

#     for idx1, idx2 in idx_list:
#         df = pd.read_csv(path)
#         df = df[["mt","refs","score", "imgid"]]
#         src, ref = [], []
#         for refs in df["refs"]:
#             refs = eval(refs)
#             src.append(refs[idx1])
#             ref.append(refs[idx2])

#         df["src"] = src
#         df["ref"] = ref
#         df["mt"] = df["mt"].astype(str)
#         df["score"] = df["score"].astype(float)
#         df["imgid"] = df["imgid"].astype(str)
#         test_dataset = df.to_dict("records")
#         test_dataset = CVPRDataset(test_dataset, "data_en/images")
#         dataset_list.append(test_dataset)

#     return dataset_list
