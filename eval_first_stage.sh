#!/bin/bash
python main.py \
--mode first_eval \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file ltrrie_fc/hm3d_fc/json/blip-test.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path XXXX \
--num_epochs 100 \
--batch_size 16 \
--clip_use True \
--dino_use True \
--llava_use True \
--detic_use True \
--embeddings_use True \
--wandb True

