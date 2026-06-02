"""
 Copyright (c) 2023, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import logging

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from torch.nn import functional as F

from models.bert import BertConfig, BertLMHeadModel
from models.bert_triple import BertConfig as BertTripleConfig
from models.bert_triple import BertLMHeadModel as BertTripleLMHeadModel
from models.grid_net import GridFeatureNetwork
from transformers import BertTokenizer
from utils.util import all_gather_with_grad, concat_all_gather


class AVBlip2(nn.Module):
    """
    BLIP2 first-stage model with Q-former
    Modalities:
        Image (CLIP)
        Video
        Audio
        Speech (Whisper)
    """

    def __init__(
        self,
        cfg,
        num_query_token=32,
        embed_dim=1536,
        max_txt_len=24,
    ):
        super().__init__()

        self.cfg = cfg

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.device = torch.device("cpu")
        self.tokenizer = self.init_tokenizer()
        self.Qformer, self.query_tokens = self.init_Qformer(num_query_token)
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        self.Qformer2, self.query_tokens2 = self.init_Qformer2(num_query_token)
        self.Qformer2.resize_token_embeddings(len(self.tokenizer))
        state_dict = self.Qformer.state_dict()
        state_dict2 = self.Qformer2.state_dict()
        for name, param in self.Qformer.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict[key_orig])
        for name, param in self.Qformer2.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict2[key_orig])

        self.img_lin = nn.Linear(self.cfg.img_dim * 2, self.cfg.bert_dim)
        self.detic_lin = nn.Linear(1280, self.cfg.bert_dim)
        self.som_lin = nn.Linear(6144, self.cfg.bert_dim)
        self.dino_lin = nn.Linear(768, self.cfg.bert_dim)
        self.llava_lin = nn.Linear(8192, self.cfg.bert_dim)
        # self.detic_combined_lin = nn.Linear(512, self.cfg.bert_dim)
        # self.detic_roberta_lin = nn.Linear(768, self.cfg.bert_dim)

        self.vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)

        self.itm_head = nn.Linear(self.Qformer.config.hidden_size, 2)

        self.temp = nn.Parameter(0.07 * torch.ones([]))

        self.max_txt_len = max_txt_len

        self.grid_net = GridFeatureNetwork(
            n_layers=3,
            d_in=512,
            dropout=0.2,
        )

    def init_tokenizer(self, truncation_side="right"):
        tokenizer = BertTokenizer.from_pretrained(
            "bert-base-uncased", truncation_side=truncation_side
        )
        tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        return tokenizer

    def load_pretrained_weights(self, pretrained_path, model_key):
        """
        Load pretrained weights into Qformer or Qformer2.

        Args:
            pretrained_path (str): Path to the pretrained model weights.
            model_key (str): Key to specify which model to load weights into ('Qformer' or 'Qformer2').
        """
        assert model_key in [
            "Qformer",
            "Qformer2",
        ], "model_key must be 'Qformer' or 'Qformer2'"
        pretrained = torch.load(pretrained_path)
        if model_key == "Qformer":
            model_to_update = self.Qformer
        else:  # model_key == 'Qformer2'
            model_to_update = self.Qformer2

        state_dict = model_to_update.state_dict()
        filtered_state_dict = {k: v for k, v in pretrained.items() if k in state_dict}
        model_to_update.load_state_dict(filtered_state_dict, strict=False)

    def init_Qformer(
        self, num_query_token=32, vision_width=512, cross_attention_freq=2
    ):
        encoder_config = BertConfig.from_pretrained("bert-base-uncased")
        encoder_config.encoder_width = vision_width
        # insert cross-attention layer every other block
        encoder_config.add_cross_attention = True
        encoder_config.cross_attention_freq = cross_attention_freq
        encoder_config.query_length = num_query_token
        Qformer = BertLMHeadModel.from_pretrained(
            "bert-base-uncased", config=encoder_config
        )
        query_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, encoder_config.hidden_size)
        )
        query_tokens.data.normal_(mean=0.0, std=encoder_config.initializer_range)
        return Qformer, query_tokens

    def init_Qformer2(
        self, num_query_token=32, vision_width=512, cross_attention_freq=2
    ):
        encoder_config2 = BertTripleConfig.from_pretrained("bert-base-uncased")
        encoder_config2.encoder_width = vision_width
        encoder_config2.add_cross_attention = True
        encoder_config2.cross_attention_freq = cross_attention_freq
        encoder_config2.query_length = num_query_token
        Qformer2 = BertTripleLMHeadModel.from_pretrained(
            "bert-base-uncased", config=encoder_config2
        )
        query_tokens2 = nn.Parameter(
            torch.zeros(1, num_query_token, encoder_config2.hidden_size)
        )
        query_tokens2.data.normal_(mean=0.0, std=encoder_config2.initializer_range)
        return Qformer2, query_tokens2

    def get_image_embeds(self, batch):
        image = batch["clip_feature"]
        if self.cfg.clip_use:
            clip_feature = batch["clip_feature"]
            clip_dest_feature = batch["clip_dest_feature"]
            clip_feature = clip_feature.to(self.device).to(torch.float32)
            clip_dest_feature = clip_dest_feature.to(self.device).to(torch.float32)
            clip_all_features = torch.cat([clip_feature, clip_dest_feature], dim=-1)
            clip_all_features = self.img_lin(clip_all_features)
            clip_all_attention_mask = (
                torch.zeros(clip_all_features.size()[:-1], dtype=torch.long)
                .to(dtype=torch.float32)
                .to(self.device)
                .unsqueeze(1)
                .unsqueeze(2)
            )
            clip_all_features, _ = self.grid_net(
                clip_all_features, clip_all_attention_mask
            )
            clip_all_features = clip_all_features.squeeze(2)
        if self.cfg.dino_use:
            dino_feature = batch["dino_feature"]
            dino_dest_feature = batch["dino_dest_feature"]
            dino_feature = dino_feature.to(self.device).to(torch.float32)
            dino_dest_feature = dino_dest_feature.to(self.device).to(torch.float32)
            dino_all_features = torch.cat([dino_feature, dino_dest_feature], dim=-1)
            dino_all_features = self.dino_lin(dino_all_features)
            dino_all_attention_mask = (
                torch.zeros(dino_all_features.size()[:-1], dtype=torch.long)
                .to(dtype=torch.float32)
                .to(self.device)
                .unsqueeze(1)
                .unsqueeze(2)
            )
            dino_all_features, _ = self.grid_net(
                dino_all_features, dino_all_attention_mask
            )
            dino_all_features = dino_all_features.squeeze(2)
        if self.cfg.vit_use:
            vit_feature = batch["vit_feature"]
            vit_dest_feature = batch["vit_dest_feature"]
            vit_feature = vit_feature.to(self.device).to(torch.float32)
            vit_dest_feature = vit_dest_feature.to(self.device).to(torch.float32)
            vit_all_features = torch.cat([vit_feature, vit_dest_feature], dim=-1)
            vit_all_attention_mask = (
                torch.zeros(vit_all_features.size()[:-1], dtype=torch.long)
                .to(dtype=torch.float32)
                .to(self.device)
                .unsqueeze(1)
                .unsqueeze(2)
            )
            vit_all_features, _ = self.grid_net(
                vit_all_features, vit_all_attention_mask
            )
            vit_all_features = vit_all_features.squeeze(2)
        if self.cfg.llava_use:
            llava_feature = batch["llava_feature"]
            llava_dest_feature = batch["llava_dest_feature"]
            llava_feature = llava_feature.to(self.device).to(torch.float32)
            llava_dest_feature = llava_dest_feature.to(self.device).to(torch.float32)
            llava_all_features = torch.cat([llava_feature, llava_dest_feature], dim=-1)
            conv_layer = nn.Conv2d(1, 1, (125, 1), stride=(248, 1)).to(self.device)
            llava_all_features = conv_layer(llava_all_features).squeeze(1)
            llava_all_features = self.llava_lin(llava_all_features)
            # llava_all_attention_mask = (
            #     torch.zeros(llava_all_features.size()[:-1], dtype=torch.long)
            #     .to(dtype=torch.float32)
            #     .to(self.device)
            #     .unsqueeze(1)
            #     .unsqueeze(2)
            # )
            # llava_all_features, _ = self.grid_net(
            #     llava_all_features, llava_all_attention_mask
            # )
            # llava_all_features = llava_all_features.squeeze(2)
        if self.cfg.detic_use:
            detic_feature = batch["detic_feature"]
            detic_dest_feature = batch["detic_dest_feature"]
            detic_roberta_feature = batch["detic_roberta_feature"]
            detic_dest_roberta_feature = batch["detic_dest_roberta_feature"]
            detic_feature = detic_feature.to(self.device).to(torch.float32)
            detic_dest_feature = detic_dest_feature.to(self.device).to(torch.float32)
            detic_roberta_feature = detic_roberta_feature.to(self.device).to(
                torch.float32
            )
            detic_dest_roberta_feature = detic_dest_roberta_feature.to(self.device).to(
                torch.float32
            )
            detic_combined_feature = torch.cat(
                [detic_feature, detic_dest_feature], dim=1
            )
            detic_roberta_combined_feature = torch.cat(
                [detic_roberta_feature, detic_dest_roberta_feature], dim=1
            )
            detic_all_features = torch.cat(
                [detic_combined_feature, detic_roberta_combined_feature], dim=-1
            )
            detic_all_features = self.detic_lin(detic_all_features)
        if self.cfg.region_low_use:
            region_low_feature = batch["region_low_feature"]
            region_low_dest_feature = batch["region_low_dest_feature"]
            region_low_feature = region_low_feature.to(self.device).to(torch.float32)
            region_low_dest_feature = region_low_dest_feature.to(self.device).to(
                torch.float32
            )
            region_low_all_features = torch.cat(
                [region_low_feature, region_low_dest_feature], dim=-1
            )
        if self.cfg.embeddings_use:
            embeddings_feature = batch["embeddings_feature"]
            embeddings_dest_feature = batch["embeddings_dest_feature"]
            embeddings_feature = embeddings_feature.to(self.device).to(torch.float32)
            embeddings_dest_feature = embeddings_dest_feature.to(self.device).to(
                torch.float32
            )
            embeddings_all_features = torch.cat(
                [embeddings_feature, embeddings_dest_feature], dim=-1
            )
            embeddings_all_features = self.som_lin(embeddings_all_features).unsqueeze(1)
        if self.cfg.region_low_use:
            region_low_feature = batch["region_low_feature"]
            region_low_dest_feature = batch["region_low_dest_feature"]
            region_low_feature = region_low_feature.to(self.device).to(torch.float32)
            region_low_dest_feature = region_low_dest_feature.to(self.device).to(
                torch.float32
            )
            region_low_all_features = torch.cat(
                [region_low_feature, region_low_dest_feature], dim=-1
            )

        image_embeds = torch.cat(
            [
                clip_all_features,
                dino_all_features,
                llava_all_features,
                detic_all_features,
                # region_low_all_features,
                embeddings_all_features,
            ],
            dim=1,
        )
        return image_embeds

    def get_two_image_embeds(self, batch):
        image = batch["clip_feature"]
        if self.cfg.clip_use:
            clip_feature = batch["clip_feature"]
            clip_dest_feature = batch["clip_dest_feature"]
            clip_feature = clip_feature.to(self.device).to(torch.float32)
            clip_dest_feature = clip_dest_feature.to(self.device).to(torch.float32)
            clip_all_features = torch.cat([clip_feature, clip_dest_feature], dim=-1)
            clip_all_features = self.img_lin(clip_all_features)
            clip_all_attention_mask = (
                torch.zeros(clip_all_features.size()[:-1], dtype=torch.long)
                .to(dtype=torch.float32)
                .to(self.device)
                .unsqueeze(1)
                .unsqueeze(2)
            )
            clip_all_features, _ = self.grid_net(
                clip_all_features, clip_all_attention_mask
            )
            clip_all_features = clip_all_features.squeeze(2)
        if self.cfg.dino_use:
            dino_feature = batch["dino_feature"]
            dino_dest_feature = batch["dino_dest_feature"]
            dino_feature = dino_feature.to(self.device).to(torch.float32)
            dino_dest_feature = dino_dest_feature.to(self.device).to(torch.float32)
            dino_all_features = torch.cat([dino_feature, dino_dest_feature], dim=-1)
            dino_all_features = self.dino_lin(dino_all_features)
            dino_all_attention_mask = (
                torch.zeros(dino_all_features.size()[:-1], dtype=torch.long)
                .to(dtype=torch.float32)
                .to(self.device)
                .unsqueeze(1)
                .unsqueeze(2)
            )
            dino_all_features, _ = self.grid_net(
                dino_all_features, dino_all_attention_mask
            )
            dino_all_features = dino_all_features.squeeze(2)
            # dino_all_features = self.dino_lin(dino_all_features)
        if self.cfg.vit_use:
            vit_feature = batch["vit_feature"]
            vit_dest_feature = batch["vit_dest_feature"]
            vit_feature = vit_feature.to(self.device).to(torch.float32)
            vit_dest_feature = vit_dest_feature.to(self.device).to(torch.float32)
            vit_all_features = torch.cat([vit_feature, vit_dest_feature], dim=-1)
            vit_all_attention_mask = (
                torch.zeros(vit_all_features.size()[:-1], dtype=torch.long)
                .to(dtype=torch.float32)
                .to(self.device)
                .unsqueeze(1)
                .unsqueeze(2)
            )
            vit_all_features, _ = self.grid_net(
                vit_all_features, vit_all_attention_mask
            )
            vit_all_features = vit_all_features.squeeze(2)
        if self.cfg.llava_use:
            llava_feature = batch["llava_feature"]
            llava_dest_feature = batch["llava_dest_feature"]
            llava_feature = llava_feature.to(self.device).to(torch.float32)
            llava_dest_feature = llava_dest_feature.to(self.device).to(torch.float32)
            llava_all_features = torch.cat([llava_feature, llava_dest_feature], dim=-1)
            # conv_layer = nn.Conv2d(1, 1, (125, 1), stride=(248, 1)).to(self.device)
            # llava_all_features = conv_layer(llava_all_features).squeeze(1)
            # llava_all_features = self.llava_lin(llava_all_features)
            conv_layer = nn.Conv2d(1, 1, kernel_size=(2485, 1), stride=(2485, 1)).to(
                self.device
            )
            llava_all_features = conv_layer(llava_all_features).squeeze(1)
            llava_all_features = self.llava_lin(llava_all_features)
            llava_all_attention_mask = (
                torch.zeros(llava_all_features.size()[:-1], dtype=torch.long)
                .to(dtype=torch.float32)
                .to(self.device)
                .unsqueeze(1)
                .unsqueeze(2)
            )
            llava_all_features, _ = self.grid_net(
                llava_all_features, llava_all_attention_mask
            )
            llava_all_features = llava_all_features.squeeze(2)
        if self.cfg.detic_use:
            detic_feature = batch["detic_feature"]
            detic_dest_feature = batch["detic_dest_feature"]
            detic_roberta_feature = batch["detic_roberta_feature"]
            detic_dest_roberta_feature = batch["detic_dest_roberta_feature"]
            detic_feature = detic_feature.to(self.device).to(torch.float32)
            detic_dest_feature = detic_dest_feature.to(self.device).to(torch.float32)
            detic_roberta_feature = detic_roberta_feature.to(self.device).to(
                torch.float32
            )
            detic_dest_roberta_feature = detic_dest_roberta_feature.to(self.device).to(
                torch.float32
            )
            detic_combined_feature = torch.cat(
                [detic_feature, detic_dest_feature], dim=1
            )
            detic_roberta_combined_feature = torch.cat(
                [detic_roberta_feature, detic_dest_roberta_feature], dim=1
            )
            # detic_combined_features = self.detic_combined_lin(detic_combined_feature)
            # detic_roberta_features = self.detic_roberta_lin(
            #     detic_roberta_combined_feature
            # )
            detic_all_features = torch.cat(
                [detic_combined_feature, detic_roberta_combined_feature], dim=-1
            )
            detic_all_features = self.detic_lin(detic_all_features)
        if self.cfg.region_low_use:
            region_low_feature = batch["region_low_feature"]
            region_low_dest_feature = batch["region_low_dest_feature"]
            region_low_feature = region_low_feature.to(self.device).to(torch.float32)
            region_low_dest_feature = region_low_dest_feature.to(self.device).to(
                torch.float32
            )
            region_low_all_features = torch.cat(
                [region_low_feature, region_low_dest_feature], dim=-1
            )
        if self.cfg.embeddings_use:
            embeddings_feature = batch["embeddings_feature"]
            embeddings_dest_feature = batch["embeddings_dest_feature"]
            embeddings_feature = embeddings_feature.to(self.device).to(torch.float32)
            embeddings_dest_feature = embeddings_dest_feature.to(self.device).to(
                torch.float32
            )
            embeddings_all_features = torch.cat(
                [embeddings_feature, embeddings_dest_feature], dim=-1
            )
            embeddings_all_features = self.som_lin(embeddings_all_features).unsqueeze(1)

        # image_embeds = torch.cat(
        #     [
        #         dino_all_features,
        #         clip_all_features,
        #         # dino_all_features,
        #         # vit_all_features,
        #         llava_all_features,
        #         # detic_all_features,
        #         # detic_roberta_features,
        #         # detic_combined_features,
        #         # region_low_all_features,
        #         # embeddings_all_features,
        #     ],
        #     dim=1,
        # )
        # image_embeds2 = torch.cat(
        #     [
        #         # dino_all_features,
        #         # clip_all_features,
        #         # dino_all_features,
        #         # vit_all_features,
        #         # llava_all_features,
        #         detic_all_features,
        #         # detic_roberta_features,
        #         # detic_combined_features,
        #         # region_low_all_features,
        #         embeddings_all_features,
        #     ],
        #     dim=1,
        # )
        return (
            dino_all_features,
            clip_all_features,
            llava_all_features,
            detic_all_features,
            embeddings_all_features,
        )

    def first(self, batch, text):
        """
        for 1st stage
        """
        image = batch["clip_feature"]
        (
            dino_all_features,
            clip_all_features,
            llava_all_features,
            detic_all_features,
            embeddings_all_features,
        ) = self.get_two_image_embeds(batch)
        image_embeds = detic_all_features
        image_embeds2 = embeddings_all_features

        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts2 = torch.ones(image_embeds2.size()[:-1], dtype=torch.long).to(
            self.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states1=image_embeds,
            encoder_hidden_states2=image_embeds2,
            encoder_attention_mask1=image_atts,
            encoder_attention_mask2=image_atts2,
            use_cache=True,
            return_dict=True,
        )

        # Output features (image)
        image_feats = F.normalize(
            self.vision_proj(query_output.last_hidden_state), dim=-1
        )

        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(self.device)

        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        # Output features (text)
        text_feat = F.normalize(
            self.text_proj(text_output.last_hidden_state[:, 0, :]), dim=-1
        )

        ###============== Image-text Contrastive ===================###
        image_feats_all = concat_all_gather(
            image_feats
        )  # [batch_size*num_gpu, num_query_tokens, embed_dim]
        text_feat_all = concat_all_gather(text_feat)  # [batch_size*num_gpu, embed_dim]
        image_feats_unsqueezed = image_feats_all.unsqueeze(1)  # Shape: [8, 1, 16, 256]
        text_feat_unsqueezed = text_feat_all.unsqueeze(-1)
        sim_q2t = torch.matmul(image_feats_unsqueezed, text_feat_unsqueezed)
        sim_q2t = sim_q2t.squeeze()
        # [batch_size, batch_size*num_gpu, num_query_tokens]

        # image-text similarity: aggregate across all query tokens
        sim_i2t, max_indices1 = sim_q2t.max(-1)
        sim_i2t = sim_i2t / self.temp

        # text-query similarity: [batch_size, batch_size*num_gpu, num_query_tokens]
        sim_t2q = torch.matmul(
            text_feat.unsqueeze(1).unsqueeze(1), image_feats_all.permute(0, 2, 1)
        ).squeeze()

        # text-image similarity: aggregate across all query tokens
        sim_t2i, max_indices = sim_t2q.max(-1)
        sim_t2i = sim_t2i / self.temp  # [batch_size, batch_size*num_gpu]

        # rank = dist.get_rank()
        rank = 1
        bs = image.size(0)
        targets = torch.linspace(0, bs - 1, bs, dtype=int).to(self.device)

        loss_itc = (
            F.cross_entropy(sim_i2t, targets, label_smoothing=0.1)
            + F.cross_entropy(sim_t2i, targets, label_smoothing=0.1)
        ) / 2

        ###============== Image-text Matching ===================###
        text_input_ids_world = concat_all_gather(text_tokens.input_ids)
        text_attention_mask_world = concat_all_gather(text_tokens.attention_mask)
        image_embeds_world = all_gather_with_grad(image_embeds)
        with torch.no_grad():
            sim_t2i_copy = sim_t2i.clone()
            for i in range(bs):
                if rank * bs + i < sim_t2i_copy.size(1):
                    sim_t2i_copy[i, rank * bs + i] = -10000
            sim_t2i = sim_t2i_copy

            sim_i2t_copy = sim_i2t.clone()
            for i in range(bs):
                if rank * bs + i < sim_i2t_copy.size(1):
                    sim_i2t_copy[i, rank * bs + i] = -10000
            sim_i2t = sim_i2t_copy

            weights_t2i = F.softmax(sim_t2i, dim=1)
            weights_i2t = F.softmax(sim_i2t, dim=1)

        # select a negative image for each text
        image_embeds_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_embeds_neg.append(image_embeds_world[neg_idx])
        image_embeds_neg = torch.stack(image_embeds_neg, dim=0)

        # select a negative text for each image
        text_ids_neg = []
        text_atts_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_i2t[b], 1).item()
            text_ids_neg.append(text_input_ids_world[neg_idx])
            text_atts_neg.append(text_attention_mask_world[neg_idx])

        text_ids_neg = torch.stack(text_ids_neg, dim=0)
        text_atts_neg = torch.stack(text_atts_neg, dim=0)

        text_ids_all = torch.cat(
            [text_tokens.input_ids, text_tokens.input_ids, text_ids_neg], dim=0
        )  # pos, pos, neg
        text_atts_all = torch.cat(
            [text_tokens.attention_mask, text_tokens.attention_mask, text_atts_neg],
            dim=0,
        )

        query_tokens_itm = self.query_tokens.expand(text_ids_all.shape[0], -1, -1)
        query_atts_itm = torch.ones(query_tokens_itm.size()[:-1], dtype=torch.long).to(
            self.device
        )
        attention_mask_all = torch.cat([query_atts_itm, text_atts_all], dim=1)

        image_embeds_all = torch.cat(
            [image_embeds, image_embeds_neg, image_embeds], dim=0
        )  # pos, neg, pos
        image_atts_all = torch.ones(image_embeds_all.size()[:-1], dtype=torch.long).to(
            self.device
        )
        ###============== Image-text Matching ===================###
        # for second embeds
        image_embeds2_world = all_gather_with_grad(image_embeds2)
        # select a negative image for each text
        image_embeds2_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_embeds2_neg.append(image_embeds2_world[neg_idx])
        image_embeds2_neg = torch.stack(image_embeds2_neg, dim=0)

        image_embeds2_all = torch.cat(
            [image_embeds2, image_embeds2_neg, image_embeds2], dim=0
        )  # pos, neg, pos
        image_atts2_all = torch.ones(
            image_embeds2_all.size()[:-1], dtype=torch.long
        ).to(self.device)

        output_itm = self.Qformer.bert(
            text_ids_all,
            query_embeds=query_tokens_itm,
            attention_mask=attention_mask_all,
            encoder_hidden_states1=image_embeds_all,
            encoder_hidden_states2=image_embeds2_all,
            encoder_attention_mask1=image_atts_all,
            encoder_attention_mask2=image_atts2_all,
            return_dict=True,
        )

        vl_embeddings = output_itm.last_hidden_state[:, : query_tokens_itm.size(1), :]
        vl_output = self.itm_head(vl_embeddings)
        logits = vl_output.mean(dim=1)

        itm_labels = torch.cat(
            [torch.ones(bs, dtype=torch.long), torch.zeros(2 * bs, dtype=torch.long)],
            dim=0,
        ).to(self.device)
        loss_itm = 5.0 * F.cross_entropy(logits, itm_labels)

        ##================= Image Captioning ========================##
        decoder_input_ids = text_tokens.input_ids.clone()
        decoder_input_ids = decoder_input_ids.clone()
        decoder_input_ids[:, 0] = self.tokenizer.bos_token_id
        labels = decoder_input_ids.masked_fill(
            decoder_input_ids == self.tokenizer.pad_token_id, -100
        )

        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
            self.device
        )
        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        lm_output = self.Qformer(
            decoder_input_ids,
            attention_mask=attention_mask,
            past_key_values=query_output.past_key_values,
            return_dict=True,
            labels=labels,
        )

        loss_lm = lm_output.loss
        total_loss = loss_itc + loss_itm + loss_lm

        return total_loss, loss_itc, loss_itm, loss_lm

    def first_triple(self, batch, text):
        """
        for 1st stage
        """
        image = batch["clip_feature"]
        (
            dino_all_features,
            clip_all_features,
            llava_all_features,
            detic_all_features,
            embeddings_all_features,
        ) = self.get_two_image_embeds(batch)
        image_embeds = dino_all_features
        image_embeds2 = clip_all_features
        image_embeds3 = llava_all_features
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts2 = torch.ones(image_embeds2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts3 = torch.ones(image_embeds3.size()[:-1], dtype=torch.long).to(
            self.device
        )

        query_tokens2 = self.query_tokens2.expand(image_embeds.shape[0], -1, -1)

        query_output = self.Qformer2.bert(
            query_embeds=query_tokens2,
            encoder_hidden_states1=image_embeds,
            encoder_hidden_states2=image_embeds2,
            encoder_hidden_states3=image_embeds3,
            encoder_attention_mask1=image_atts,
            encoder_attention_mask2=image_atts2,
            encoder_attention_mask3=image_atts3,
            use_cache=True,
            return_dict=True,
        )

        # Output features (image)
        image_feats = F.normalize(
            self.vision_proj(query_output.last_hidden_state), dim=-1
        )

        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(self.device)

        text_output = self.Qformer2.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        # Output features (text)
        text_feat = F.normalize(
            self.text_proj(text_output.last_hidden_state[:, 0, :]), dim=-1
        )

        ###============== Image-text Contrastive ===================###
        image_feats_all = concat_all_gather(
            image_feats
        )  # [batch_size*num_gpu, num_query_tokens, embed_dim]
        text_feat_all = concat_all_gather(text_feat)  # [batch_size*num_gpu, embed_dim]
        image_feats_unsqueezed = image_feats_all.unsqueeze(1)  # Shape: [8, 1, 16, 256]
        text_feat_unsqueezed = text_feat_all.unsqueeze(-1)
        sim_q2t = torch.matmul(image_feats_unsqueezed, text_feat_unsqueezed).squeeze()
        # [batch_size, batch_size*num_gpu, num_query_tokens]

        # image-text similarity: aggregate across all query tokens
        sim_i2t, _ = sim_q2t.max(-1)
        sim_i2t = sim_i2t / self.temp

        # text-query similarity: [batch_size, batch_size*num_gpu, num_query_tokens]
        sim_t2q = torch.matmul(
            text_feat.unsqueeze(1).unsqueeze(1), image_feats_all.permute(0, 2, 1)
        ).squeeze()

        # text-image similarity: aggregate across all query tokens
        sim_t2i, _ = sim_t2q.max(-1)
        sim_t2i = sim_t2i / self.temp  # [batch_size, batch_size*num_gpu]

        # rank = dist.get_rank()
        rank = 1
        bs = image.size(0)
        targets = torch.linspace(0, bs - 1, bs, dtype=int).to(self.device)
        loss_itc = (
            F.cross_entropy(sim_i2t, targets, label_smoothing=0.1)
            + F.cross_entropy(sim_t2i, targets, label_smoothing=0.1)
        ) / 2

        ###============== Image-text Matching ===================###
        text_input_ids_world = concat_all_gather(text_tokens.input_ids)
        text_attention_mask_world = concat_all_gather(text_tokens.attention_mask)
        image_embeds_world = all_gather_with_grad(image_embeds)
        with torch.no_grad():
            # if "image_id" in samples.keys():
            #     mask = torch.eq(image_ids, image_ids_all.t())
            #     sim_t2i.masked_fill_(mask, -10000)
            #     sim_i2t.masked_fill_(mask, -10000)
            # else:
            sim_t2i_copy = sim_t2i.clone()
            for i in range(bs):
                if rank * bs + i < sim_t2i_copy.size(1):
                    sim_t2i_copy[i, rank * bs + i] = -10000
            sim_t2i = sim_t2i_copy

            sim_i2t_copy = sim_i2t.clone()
            for i in range(bs):
                if rank * bs + i < sim_i2t_copy.size(1):
                    sim_i2t_copy[i, rank * bs + i] = -10000
            sim_i2t = sim_i2t_copy

            weights_t2i = F.softmax(sim_t2i, dim=1)
            weights_i2t = F.softmax(sim_i2t, dim=1)

        # select a negative image for each text
        image_embeds_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_embeds_neg.append(image_embeds_world[neg_idx])
        image_embeds_neg = torch.stack(image_embeds_neg, dim=0)

        # select a negative text for each image
        text_ids_neg = []
        text_atts_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_i2t[b], 1).item()
            text_ids_neg.append(text_input_ids_world[neg_idx])
            text_atts_neg.append(text_attention_mask_world[neg_idx])

        text_ids_neg = torch.stack(text_ids_neg, dim=0)
        text_atts_neg = torch.stack(text_atts_neg, dim=0)

        text_ids_all = torch.cat(
            [text_tokens.input_ids, text_tokens.input_ids, text_ids_neg], dim=0
        )  # pos, pos, neg
        text_atts_all = torch.cat(
            [text_tokens.attention_mask, text_tokens.attention_mask, text_atts_neg],
            dim=0,
        )

        query_tokens_itm = self.query_tokens.expand(text_ids_all.shape[0], -1, -1)
        query_atts_itm = torch.ones(query_tokens_itm.size()[:-1], dtype=torch.long).to(
            self.device
        )
        attention_mask_all = torch.cat([query_atts_itm, text_atts_all], dim=1)

        image_embeds_all = torch.cat(
            [image_embeds, image_embeds_neg, image_embeds], dim=0
        )  # pos, neg, pos
        image_atts_all = torch.ones(image_embeds_all.size()[:-1], dtype=torch.long).to(
            self.device
        )
        ###============== Image-text Matching ===================###
        # for second embeds
        image_embeds2_world = all_gather_with_grad(image_embeds2)
        # select a negative image for each text
        image_embeds2_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_embeds2_neg.append(image_embeds2_world[neg_idx])
        image_embeds2_neg = torch.stack(image_embeds2_neg, dim=0)

        image_embeds2_all = torch.cat(
            [image_embeds2, image_embeds2_neg, image_embeds2], dim=0
        )  # pos, neg, pos
        image_atts2_all = torch.ones(
            image_embeds2_all.size()[:-1], dtype=torch.long
        ).to(self.device)
        ###============== Image-text Matching ===================###
        # for third embeds
        image_embeds3_world = all_gather_with_grad(image_embeds3)
        # select a negative image for each text
        image_embeds3_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_embeds3_neg.append(image_embeds3_world[neg_idx])
        image_embeds3_neg = torch.stack(image_embeds3_neg, dim=0)

        image_embeds3_all = torch.cat(
            [image_embeds3, image_embeds3_neg, image_embeds3], dim=0
        )  # pos, neg, pos
        image_atts3_all = torch.ones(
            image_embeds3_all.size()[:-1], dtype=torch.long
        ).to(self.device)

        output_itm = self.Qformer2.bert(
            text_ids_all,
            query_embeds=query_tokens_itm,
            attention_mask=attention_mask_all,
            encoder_hidden_states1=image_embeds_all,
            encoder_hidden_states2=image_embeds2_all,
            encoder_hidden_states3=image_embeds3_all,
            encoder_attention_mask1=image_atts_all,
            encoder_attention_mask2=image_atts2_all,
            encoder_attention_mask3=image_atts3_all,
            return_dict=True,
        )

        vl_embeddings = output_itm.last_hidden_state[:, : query_tokens_itm.size(1), :]
        vl_output = self.itm_head(vl_embeddings)
        logits = vl_output.mean(dim=1)

        itm_labels = torch.cat(
            [torch.ones(bs, dtype=torch.long), torch.zeros(2 * bs, dtype=torch.long)],
            dim=0,
        ).to(self.device)
        loss_itm = 5.0 * F.cross_entropy(logits, itm_labels)

        ##================= Image Captioning ========================##
        decoder_input_ids = text_tokens.input_ids.clone()
        decoder_input_ids = decoder_input_ids.clone()
        decoder_input_ids[:, 0] = self.tokenizer.bos_token_id
        labels = decoder_input_ids.masked_fill(
            decoder_input_ids == self.tokenizer.pad_token_id, -100
        )

        query_atts = torch.ones(query_tokens2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        lm_output = self.Qformer2(
            decoder_input_ids,
            attention_mask=attention_mask,
            past_key_values=query_output.past_key_values,
            return_dict=True,
            labels=labels,
        )

        loss_lm = lm_output.loss
        total_loss = loss_itc + loss_itm + loss_lm

        return total_loss, loss_itc, loss_itm, loss_lm

    @torch.no_grad()
    def generate(
        self,
        batch,
        use_nucleus_sampling=True,
        num_beams=3,
        max_length=30,
        min_length=3,
        top_p=0.9,
    ):

        image = batch["clip_feature"]
        (
            dino_all_features,
            clip_all_features,
            llava_all_features,
            detic_all_features,
            embeddings_all_features,
        ) = self.get_two_image_embeds(batch)
        image_embeds = detic_all_features
        image_embeds2 = embeddings_all_features
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts2 = torch.ones(image_embeds2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        if not use_nucleus_sampling:
            image_embeds = image_embeds.repeat_interleave(num_beams, dim=0)
        else:
            num_beams = 1
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            self.device
        )

        model_kwargs = {
            "encoder_hidden_states1": image_embeds,
            "encoder_hidden_states2": image_embeds2,
            "encoder_attention_mask1": image_atts,
            "encoder_attention_mask2": image_atts2,
        }

        input_ids = (
            torch.LongTensor(image.size(0), 1)
            .fill_(self.tokenizer.bos_token_id)
            .to(self.device)
        )
        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)

        outputs = self.Qformer.generate(
            input_ids=input_ids,
            query_embeds=query_tokens,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            do_sample=use_nucleus_sampling,
            top_p=top_p,
            eos_token_id=self.tokenizer.sep_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            **model_kwargs,
        )

        captions = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return captions

    @torch.no_grad()
    def generate_triple(
        self,
        batch,
        use_nucleus_sampling=True,
        num_beams=3,
        max_length=30,
        min_length=3,
        top_p=0.9,
    ):

        image = batch["clip_feature"]
        (
            dino_all_features,
            clip_all_features,
            llava_all_features,
            detic_all_features,
            embeddings_all_features,
        ) = self.get_two_image_embeds(batch)
        image_embeds = dino_all_features
        image_embeds2 = clip_all_features
        image_embeds3 = llava_all_features

        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts2 = torch.ones(image_embeds2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts3 = torch.ones(image_embeds3.size()[:-1], dtype=torch.long).to(
            self.device
        )

        model_kwargs = {
            "encoder_hidden_states1": image_embeds,
            "encoder_hidden_states2": image_embeds2,
            "encoder_hidden_states3": image_embeds3,
            "encoder_attention_mask1": image_atts,
            "encoder_attention_mask2": image_atts2,
            "encoder_attention_mask3": image_atts3,
        }

        input_ids = (
            torch.LongTensor(image.size(0), 1)
            .fill_(self.tokenizer.bos_token_id)
            .to(self.device)
        )
        query_tokens2 = self.query_tokens2.expand(image_embeds.shape[0], -1, -1)

        outputs = self.Qformer2.generate(
            input_ids=input_ids,
            query_embeds=query_tokens2,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            do_sample=use_nucleus_sampling,
            top_p=top_p,
            eos_token_id=self.tokenizer.sep_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            **model_kwargs,
        )

        captions = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return captions
