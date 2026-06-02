import json

# JSONファイルを読み込む
with open("src/dense_eval2.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# 新しいデータを格納する辞書
new_data = {}

# 各エントリのcontentを抽出し、{i}_dest形式で新しい辞書に追加
for i, entry in enumerate(data):
    new_data[f"{i}_tar"] = entry["content"]

# 新しいデータをJSONファイルに書き込む
with open("new_dense_tar1.json", "w", encoding="utf-8") as file:
    json.dump(new_data, file, ensure_ascii=False, indent=4)


# 各エントリのcontentを抽出し、{i}_dest形式で新しい辞書に追加
for i, entry in enumerate(data):
    new_data[f"{i}_dest"] = entry["content"]

# 新しいデータをJSONファイルに書き込む
with open("new_dense_de.json", "w", encoding="utf-8") as file:
    json.dump(new_data, file, ensure_ascii=False, indent=4)
