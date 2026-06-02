#!/bin/bash
set -e
python main.py \
--mode third_eval \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file ltrrie_fc/hm3d_fc/json/blip-test.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path  ltrrie_fc/hm3d_fc/ltrrie_model/model_epoch_5_20241018-162550-third.pth \
--model_path ltrrie_fc/hm3d_fc/ltrrie_model/ \
--num_epochs 5 \
--batch_size 24 \
--learning_rate 0.0000005 \
--clip_use True \
--dino_use True \
--llava_use False \
--detic_use True \
--embeddings_use True \
--wandb True


python main.py \
--mode third_eval \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file ltrrie_fc/hm3d_fc/json/blip-test.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path  ltrrie_fc/hm3d_fc/ltrrie_model/model_epoch_4_20241019-132810-second.pth \
--model_path ltrrie_fc/hm3d_fc/ltrrie_model/ \
--num_epochs 5 \
--batch_size 24 \
--learning_rate 0.0000005 \
--clip_use True \
--dino_use False \
--llava_use True \
--detic_use True \
--embeddings_use True \
--wandb True


python main.py \
--mode third_eval \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file ltrrie_fc/hm3d_fc/json/blip-test.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path  ltrrie_fc/hm3d_fc/ltrrie_model/model_epoch_3_20241019-210212-third.pth \
--model_path ltrrie_fc/hm3d_fc/ltrrie_model/ \
--num_epochs 5 \
--batch_size 24 \
--learning_rate 0.0000005 \
--clip_use False \
--dino_use True \
--llava_use True \
--detic_use True \
--embeddings_use True \
--wandb True



python main.py \
--mode third_eval \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file ltrrie_fc/hm3d_fc/json/blip-test.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path  ltrrie_fc/hm3d_fc/ltrrie_model/model_epoch_4_20241021-010234-third.pth \
--model_path ltrrie_fc/hm3d_fc/ltrrie_model/ \
--num_epochs 5 \
--batch_size 24 \
--learning_rate 0.0000005 \
--clip_use False \
--dino_use False \
--llava_use True \
--detic_use True \
--embeddings_use True \
--wandb True



python main.py \
--mode third_eval \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file ltrrie_fc/hm3d_fc/json/blip-test.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path  ltrrie_fc/hm3d_fc/ltrrie_model/model_epoch_4_20241021-080135-third.pth \
--model_path ltrrie_fc/hm3d_fc/ltrrie_model/ \
--num_epochs 5 \
--batch_size 24 \
--learning_rate 0.0000005 \
--clip_use False \
--dino_use True \
--llava_use False \
--detic_use True \
--embeddings_use True \
--wandb True



python main.py \
--mode third_eval \
--train_json_file ltrrie_fc/hm3d_fc/json/blip-train.json \
--eval_json_file ltrrie_fc/hm3d_fc/json/blip-test.json \
--root_dir ltrrie_fc/hm3d_fc \
--pretrained_model_path  ltrrie_fc/hm3d_fc/ltrrie_model/model_epoch_4_20241021-150108-third.pth\
--model_path ltrrie_fc/hm3d_fc/ltrrie_model/ \
--num_epochs 5 \
--batch_size 24 \
--learning_rate 0.0000005 \
--clip_use True \
--dino_use False \
--llava_use False \
--detic_use True \
--embeddings_use True \
--wandb True
