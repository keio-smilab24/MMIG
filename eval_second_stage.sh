#!/bin/bash
python main.py \
--mode second_eval \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file ltrrie_fc/hm3d_fc/json/blip-test.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path XXXX \
--clip_use True \
--dino_use True \
--llava_use True \
--detic_use True \
--embeddings_use True \
--num_epochs 100 \
--batch_size 24 \
--wandb True