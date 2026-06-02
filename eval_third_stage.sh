#!/bin/bash
python main.py \
--mode third_eval \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file /home/initial/SMI/LAVIS/ltrrie_fc/mp3d_fc/mp3d.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path XXXX \
--num_epochs 10 \
--batch_size 1 \
--learning_rate 0.0000005 \
--clip_use True \
--dino_use True \
--llava_use True \
--detic_use True \
--embeddings_use True \
--wandb True