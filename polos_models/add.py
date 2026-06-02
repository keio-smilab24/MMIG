import torch

# チェックポイントファイルをロード
checkpoint = torch.load("/disc2/kapikei/LAVIS/polos_models/reprod.ckpt")

# 'pytorch-lightning_version' キーを追加
checkpoint["pytorch-lightning_version"] = (
    "2.3.0"  # 使用しているバージョンに合わせて変更
)

# 修正したチェックポイントファイルを保存
torch.save(checkpoint, "/disc2/kapikei/LAVIS/polos_models/reprod.ckpt")
