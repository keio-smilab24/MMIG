#!/bin/bash
python main.py \
--mode second \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file ltrrie_fc/hm3d_fc/json/blip-validate.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path XXXX \
--pretrained_second_model_path XXXX \
--model_path ltrrie_fc/hm3d_fc/ltrrie_model/ \
--num_epochs 100 \
--batch_size 24 \
--clip_use True \
--dino_use True \
--llava_use True \
--detic_use True \
--embeddings_use True \
--wandb True


