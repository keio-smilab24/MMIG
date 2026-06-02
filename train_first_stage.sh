#!/bin/bash
for i in {1..5}
do
    python main.py \
    --mode first-triple \
    --train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
    --eval_json_file ltrrie_fc/hm3d_fc/json/blip-validate.json \
    --root_dir ltrrie_fc/hm3d_fc \
    --model_path ltrrie_fc/hm3d_fc/ltrrie_model/ \
    --num_epochs 100 \
    --batch_size 32 \
    --clip_use True \
    --dino_use True \
    --llava_use False \
    --detic_use True \
    --embeddings_use True \
    --wandb True
done
# 
# --detic_use True \
# --embeddings_use True \


