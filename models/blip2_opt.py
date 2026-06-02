"""
 Copyright (c) 2023, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import logging
from types import MethodType

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version
from torch.cuda.amp import autocast as autocast

import transformers
from models.blip2_qformer import AVBlip2
from src.eval import (
    evaluate_caption_metrics,
    evaluate_polos_metrics_direct,
    evaluate_spice_metrics,
)

# from lavis.models.blip2_models.modeling_opt import OPTForCausalLM, OPTConfig
from transformers import AutoTokenizer, OPTConfig, OPTForCausalLM


class BeamSearchNode(object):
    def __init__(self, previousNode, wordId, logProb, length):
        self.prevNode = previousNode
        self.wordid = wordId
        self.logp = logProb
        self.leng = length

    def eval(self, alpha=1.0):
        """
        ノードの評価関数。長さ正規化された対数確率を計算します。
        """
        return self.logp / float(self.leng + 1) ** alpha


class AVBlip2OPT(AVBlip2):
    """
    BLIP2 OPT model.
    Supported model types:
        - pretrained_opt2.7b: pretrained model with OPT2.7b
        - pretrained_opt6.7b: pretrained model with OPT6.7b
        - caption_coco_opt2.7b: fintuned image captioning model with OPT2.7b
        - caption_coco_opt6.7b: fintuned image captioning model with OPT6.7b
    Usage:
        >>> from lavis.models import load_model
        >>> model = load_model("blip2_opt", "caption_coco_opt2.7b")
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain_opt2.7b": "configs/models/blip2/blip2_pretrain_opt2.7b.yaml",
        "pretrain_opt6.7b": "configs/models/blip2/blip2_pretrain_opt6.7b.yaml",
        "caption_coco_opt2.7b": "configs/models/blip2/blip2_caption_opt2.7b.yaml",
        "caption_coco_opt6.7b": "configs/models/blip2/blip2_caption_opt6.7b.yaml",
    }

    def __init__(
        self,
        cfg,
        num_query_token=32,
        embed_dim=1536,
        max_txt_len=24,
        opt_model="facebook/opt-2.7b",
        # opt_model="facebook/opt-1.3b",
        # opt_model="facebook/opt-350m",
        prompt="",
    ):
        """
        apply_lemmatizer: when set to True, postprocess predict_answers() result with lemmas.
        """
        super().__init__(cfg)
        self.cfg = cfg

        transformers_version = version.parse(transformers.__version__)
        # assert transformers_version >= version.parse(
        #     "4.27"
        # ), "BLIP-2 OPT requires transformers>=4.27"

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.device = torch.device("cpu")
        self.tokenizer = self.init_tokenizer()

        self.Qformer, self.query_tokens = self.init_Qformer(num_query_token)
        self.Qformer2, self.query_tokens2 = self.init_Qformer2(num_query_token)
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        self.Qformer2.resize_token_embeddings(len(self.tokenizer))

        self.opt_tokenizer = AutoTokenizer.from_pretrained(opt_model, use_fast=False)
        self.opt_model = OPTForCausalLM.from_pretrained(
            opt_model, torch_dtype=torch.float16
        )
        for name, param in self.opt_model.named_parameters():
            param.requires_grad = False
        self.eos_token_id = self.opt_tokenizer(
            "\n", add_special_tokens=False
        ).input_ids[0]

        self.opt_proj = nn.Linear(
            self.Qformer.config.hidden_size, self.opt_model.config.hidden_size
        )
        self.opt_proj2 = nn.Linear(
            self.Qformer2.config.hidden_size, self.opt_model.config.hidden_size
        )

        self.max_txt_len = max_txt_len
        self.prompt = prompt
        prompt_tokens = self.opt_tokenizer(self.prompt, return_tensors="pt")
        self.prompt_length = prompt_tokens.attention_mask.sum(1)

        self.img_lin = nn.Linear(self.cfg.img_dim * 2, self.cfg.bert_dim)
        self.detic_lin = nn.Linear(1280, self.cfg.bert_dim)
        self.som_lin = nn.Linear(6144, self.cfg.bert_dim)

        self.vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)

        self.itm_head = nn.Linear(self.Qformer.config.hidden_size, 2)

        self.temp = nn.Parameter(0.07 * torch.ones([]))
        self.reward_baseline_history = []
        self.moving_average_window = 10

    def second(self, batch, text):
        """
        for 2nd stage
        """
        image = batch["clip_feature"]
        image_embeds, image_embeds2, image_embeds3, image_embeds4, image_embeds5 = (
            self.get_two_image_embeds(batch)
        )
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts2 = torch.ones(image_embeds2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts3 = torch.ones(image_embeds3.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts4 = torch.ones(image_embeds4.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts5 = torch.ones(image_embeds5.size()[:-1], dtype=torch.long).to(
            self.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states1=image_embeds4,
            encoder_hidden_states2=image_embeds5,
            encoder_attention_mask1=image_atts4,
            encoder_attention_mask2=image_atts5,
            return_dict=True,
        )
        query_output2 = self.Qformer2.bert(
            query_embeds=query_tokens,
            encoder_hidden_states1=image_embeds,
            encoder_hidden_states2=image_embeds2,
            encoder_hidden_states3=image_embeds3,
            encoder_attention_mask1=image_atts,
            encoder_attention_mask2=image_atts2,
            encoder_attention_mask3=image_atts3,
            return_dict=True,
        )

        inputs_opt = self.opt_proj(query_output.last_hidden_state)
        inputs_opt2 = self.opt_proj2(query_output2.last_hidden_state)
        atts_opt = torch.ones(inputs_opt.size()[:-1], dtype=torch.long).to(self.device)
        atts_opt2 = torch.ones(inputs_opt2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        inputs_opt = torch.cat([inputs_opt, inputs_opt2], dim=1)
        atts_opt = torch.cat([atts_opt, atts_opt2], dim=1)

        self.opt_tokenizer.padding_side = "right"

        text = [t + "\n" for t in text]

        opt_tokens = self.opt_tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
        ).to(self.device)

        targets = opt_tokens.input_ids.masked_fill(
            opt_tokens.input_ids == self.opt_tokenizer.pad_token_id, -100
        )
        if self.prompt:
            targets[:, : self.prompt_length] = -100  # do not apply loss to the prompt

        empty_targets = (
            torch.ones(atts_opt.size(), dtype=torch.long).to(self.device).fill_(-100)
        )
        targets = torch.cat([empty_targets, targets], dim=1)

        inputs_embeds = self.opt_model.model.decoder.embed_tokens(opt_tokens.input_ids)
        inputs_embeds = torch.cat([inputs_opt, inputs_embeds], dim=1)
        attention_mask = torch.cat([atts_opt, opt_tokens.attention_mask], dim=1)

        # with self.maybe_autocast():
        with torch.cuda.amp.autocast(dtype=torch.float16):
            outputs = self.opt_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=targets,
            )
        loss = outputs.loss

        return loss

    def third(self, batch, text, polos, b_s):
        """
        for 3rd stage with SCST
        """
        num_beams = 3
        outputs, sequence_scores = self.train_generate(batch, b_s, num_beams=num_beams)
        hypotheses = {}
        references = {}
        caption_pairs = []
        idx = 0
        for b in range(len(outputs)):
            generated_caption = outputs[b]
            generated_caption = outputs[b]
            actual_caption = text[b // num_beams]
            hypotheses[idx] = [generated_caption]
            references[idx] = [actual_caption]
            caption_pairs.append(
                {
                    "imgid": batch["image_path"][b // num_beams],
                    "refs": [actual_caption],
                    "mt": generated_caption,
                }
            )
            idx += 1
        text = [t + "\n" for t in text]

        opt_tokens = self.opt_tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
        ).to(self.device)

        targets = opt_tokens.input_ids.masked_fill(
            opt_tokens.input_ids == self.opt_tokenizer.pad_token_id, -100
        )
        loss = self.update_with_scst(
            hypotheses,
            references,
            caption_pairs,
            sequence_scores,
            polos,
            b_s,
            self.device,
        )
        return loss

    def update_with_scst(
        self,
        hypotheses,
        references,
        caption_pairs,
        sequences_scores,
        polos,
        b_s,
        device,
    ):
        scores, all_scores = evaluate_spice_metrics(hypotheses, references)

        # spice_rewards = all_scores["spice"]
        # spice_rewards = torch.tensor(
        #     [score["All"]["f"] for score in spice_rewards],
        #     dtype=torch.float32,
        #     device=device,
        # )

        cider_rewards = torch.tensor(
            all_scores["cider"], dtype=torch.float32, device=device
        )
        polos_score, polos_reward = evaluate_polos_metrics_direct(caption_pairs, polos)

        polos_reward = torch.tensor(polos_reward, dtype=torch.float32, device=device)
        combined_reward = (cider_rewards + polos_reward) / 2

        reward = combined_reward.view(b_s, 3)
        reward_baseline = torch.mean(reward, -1, keepdim=True)
        loss = -(sequences_scores) * (reward - reward_baseline)
        loss = torch.mean(loss)
        return loss

    def train_generate(
        self,
        batch,
        b_s,
        input_prompt=None,
        use_nucleus_sampling=False,
        num_beams=3,
        max_length=30,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.0,
        length_penalty=1.0,
        num_captions=3,
        temperature=1,
    ):
        """
        Args:
            samples (dict): A dictionary containing the following keys:
                - image (torch.Tensor): A tensor of shape (batch_size, 3, H, W)
            use_nucleus_sampling (bool): Whether to use nucleus sampling. If False, use top-k sampling.
            num_beams (int): Number of beams for beam search. 1 means no beam search.
            max_length (int): The maximum length of the sequence to be generated.
            min_length (int): The minimum length of the sequence to be generated.
            top_p (float): The cumulative probability for nucleus sampling.
            repetition_penalty (float): The parameter for repetition penalty. 1.0 means no penalty.
            num_captions (int): Number of captions to be generated for each image.
        Returns:
            captions (list): A list of strings of length batch_size * num_captions.
        """
        image = batch["clip_feature"]
        image_embeds, image_embeds2, image_embeds3, image_embeds4, image_embeds5 = (
            self.get_two_image_embeds(batch)
        )
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts2 = torch.ones(image_embeds2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts3 = torch.ones(image_embeds3.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts4 = torch.ones(image_embeds4.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts5 = torch.ones(image_embeds5.size()[:-1], dtype=torch.long).to(
            self.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states1=image_embeds4,
            encoder_hidden_states2=image_embeds5,
            encoder_attention_mask1=image_atts4,
            encoder_attention_mask2=image_atts5,
            return_dict=True,
        )
        query_output2 = self.Qformer2.bert(
            query_embeds=query_tokens,
            encoder_hidden_states1=image_embeds,
            encoder_hidden_states2=image_embeds2,
            encoder_hidden_states3=image_embeds3,
            encoder_attention_mask1=image_atts,
            encoder_attention_mask2=image_atts2,
            encoder_attention_mask3=image_atts3,
            return_dict=True,
        )

        inputs_opt = self.opt_proj(query_output.last_hidden_state)
        inputs_opt2 = self.opt_proj2(query_output2.last_hidden_state)
        atts_opt = torch.ones(inputs_opt.size()[:-1], dtype=torch.long).to(self.device)
        atts_opt2 = torch.ones(inputs_opt2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        inputs_opt = torch.cat([inputs_opt, inputs_opt2], dim=1)
        atts_opt = torch.cat([atts_opt, atts_opt2], dim=1)
        if input_prompt:
            prompt = input_prompt
        else:
            prompt = self.prompt

        prompt = [prompt] * image.size(0)

        opt_tokens = self.opt_tokenizer(
            prompt,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
        ).to(self.device)
        attention_mask = torch.cat([atts_opt, opt_tokens.attention_mask], dim=1)

        # new version for transformers>=4.27
        inputs_embeds = self.opt_model.get_input_embeddings()(opt_tokens.input_ids)
        # inputs_embeds = self.opt_model.model.decoder.embed_tokens(opt_tokens.input_ids)
        inputs_embeds = torch.cat([inputs_opt, inputs_embeds], dim=1)

        inputs_embeds = inputs_embeds.half()

        outputs = self.opt_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            do_sample=use_nucleus_sampling,
            top_p=top_p,
            temperature=temperature,
            num_beams=num_beams,
            max_length=max_length,
            min_length=min_length,
            eos_token_id=self.eos_token_id,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            num_return_sequences=num_captions,
            output_scores=True,
            return_dict_in_generate=True,
        )

        output_text = self.opt_tokenizer.batch_decode(
            outputs.sequences, skip_special_tokens=True
        )
        output_text = [text.strip() for text in output_text]

        transition_scores = self.opt_model.compute_transition_scores(
            outputs.sequences,
            outputs.scores,
            outputs.beam_indices,
            normalize_logits=False,
        )
        output_length = torch.sum(transition_scores < 0, dim=1)
        sequences_scores = transition_scores.sum(dim=1) / (output_length**1.0)
        sequences_scores = sequences_scores.view(b_s, num_beams)  # [batch, num_beams]
        return output_text, sequences_scores

    @torch.no_grad()
    def generate(
        self,
        batch,
        input_prompt=None,
        use_nucleus_sampling=False,
        num_beams=5,
        max_length=30,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.0,
        length_penalty=1.0,
        num_captions=1,
        temperature=1,
    ):
        """
        Args:
            samples (dict): A dictionary containing the following keys:
                - image (torch.Tensor): A tensor of shape (batch_size, 3, H, W)
            use_nucleus_sampling (bool): Whether to use nucleus sampling. If False, use top-k sampling.
            num_beams (int): Number of beams for beam search. 1 means no beam search.
            max_length (int): The maximum length of the sequence to be generated.
            min_length (int): The minimum length of the sequence to be generated.
            top_p (float): The cumulative probability for nucleus sampling.
            repetition_penalty (float): The parameter for repetition penalty. 1.0 means no penalty.
            num_captions (int): Number of captions to be generated for each image.
        Returns:
            captions (list): A list of strings of length batch_size * num_captions.
        """
        image = batch["clip_feature"]
        image_embeds, image_embeds2, image_embeds3, image_embeds4, image_embeds5 = (
            self.get_two_image_embeds(batch)
        )
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts2 = torch.ones(image_embeds2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts3 = torch.ones(image_embeds3.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts4 = torch.ones(image_embeds4.size()[:-1], dtype=torch.long).to(
            self.device
        )
        image_atts5 = torch.ones(image_embeds5.size()[:-1], dtype=torch.long).to(
            self.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states1=image_embeds4,
            encoder_hidden_states2=image_embeds5,
            encoder_attention_mask1=image_atts4,
            encoder_attention_mask2=image_atts5,
            return_dict=True,
        )
        query_output2 = self.Qformer2.bert(
            query_embeds=query_tokens,
            encoder_hidden_states1=image_embeds,
            encoder_hidden_states2=image_embeds2,
            encoder_hidden_states3=image_embeds3,
            encoder_attention_mask1=image_atts,
            encoder_attention_mask2=image_atts2,
            encoder_attention_mask3=image_atts3,
            return_dict=True,
        )

        inputs_opt = self.opt_proj(query_output.last_hidden_state)
        inputs_opt2 = self.opt_proj2(query_output2.last_hidden_state)
        atts_opt = torch.ones(inputs_opt.size()[:-1], dtype=torch.long).to(self.device)
        atts_opt2 = torch.ones(inputs_opt2.size()[:-1], dtype=torch.long).to(
            self.device
        )
        inputs_opt = torch.cat([inputs_opt, inputs_opt2], dim=1)
        atts_opt = torch.cat([atts_opt, atts_opt2], dim=1)
        if input_prompt:
            prompt = input_prompt
        else:
            prompt = self.prompt

        prompt = [prompt] * image.size(0)

        opt_tokens = self.opt_tokenizer(
            prompt,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
        ).to(self.device)
        attention_mask = torch.cat([atts_opt, opt_tokens.attention_mask], dim=1)

        # new version for transformers>=4.27
        inputs_embeds = self.opt_model.get_input_embeddings()(opt_tokens.input_ids)
        # inputs_embeds = self.opt_model.model.decoder.embed_tokens(opt_tokens.input_ids)
        inputs_embeds = torch.cat([inputs_opt, inputs_embeds], dim=1)

        inputs_embeds = inputs_embeds.half()
        outputs = self.opt_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            do_sample=use_nucleus_sampling,
            top_p=top_p,
            temperature=temperature,
            num_beams=num_beams,
            max_length=max_length,
            min_length=min_length,
            eos_token_id=self.eos_token_id,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            num_return_sequences=num_captions,
            output_scores=True,
            return_dict_in_generate=True,
        )
        sequences_scores = outputs.sequences_scores

        output_text = self.opt_tokenizer.batch_decode(
            outputs.sequences, skip_special_tokens=True
        )
        output_text = [text.strip() for text in output_text]
        return output_text, sequences_scores

    def predict_answers(
        self,
        samples,
        num_beams=5,
        inference_method="generate",
        max_len=10,
        min_len=1,
        num_ans_candidates=128,
        answer_list=None,
        prompt="",
        length_penalty=0,
        **kwargs,
    ):
        image = samples["image"]
        with self.maybe_autocast():
            image_embeds = self.ln_vision(self.visual_encoder(image))
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
                self.device
            )

            query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )

            inputs_opt = self.opt_proj(query_output.last_hidden_state)
            atts_opt = torch.ones(inputs_opt.size()[:-1], dtype=torch.long).to(
                self.device
            )

            if isinstance(samples["text_input"], str):
                samples["text_input"] = [samples["text_input"]]
            if prompt:
                text_input = [
                    prompt.format(question) for question in samples["text_input"]
                ]
            else:
                text_input = samples["text_input"]

            self.opt_tokenizer.padding_side = "left"
            opt_tokens = self.opt_tokenizer(
                text_input,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
            ).to(self.device)

            attention_mask = torch.cat([atts_opt, opt_tokens.attention_mask], dim=1)

            # require transformers>=4.27
            inputs_embeds = self.opt_model.get_input_embeddings()(opt_tokens.input_ids)
            inputs_embeds = torch.cat([inputs_opt, inputs_embeds], dim=1)

            outputs = self.opt_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=num_beams,
                max_new_tokens=max_len,
                min_length=min_len,
                eos_token_id=self.eos_token_id,
                length_penalty=length_penalty,
            )
            output_text = self.opt_tokenizer.batch_decode(
                outputs, skip_special_tokens=True
            )
            output_text = [text.strip() for text in output_text]
        if self._apply_lemmatizer or (
            "apply_lemmatizer" in samples.keys() and samples["apply_lemmatizer"]
        ):
            output_text = self._lemmatize(output_text)

        return output_text

    def _lemmatize(self, answers):
        def apply(answer):
            doc = self.lemmatizer(answer)

            words = []
            for token in doc:
                if token.pos_ in ["NOUN", "VERB"]:
                    words.append(token.lemma_)
                else:
                    words.append(token.text)
            answer = " ".join(words)

            return answer

        return [apply(answer) for answer in answers]

    @property
    def lemmatizer(self):
        if self._lemmatizer is None:
            try:
                import spacy

                self._lemmatizer = spacy.load("en_core_web_sm")
            except ImportError:
                logging.error(
                    """
                    Please install spacy and en_core_web_sm model to apply lemmatization.
                    python -m spacy download en_core_web_sm
                    OR
                    import spacy.cli
                    spacy.cli.download("en_core_web_sm")
                    """
                )
                exit(1)

        return self._lemmatizer

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        num_query_token = cfg.get("num_query_token")
        opt_model = cfg.get("opt_model")

        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)

        prompt = cfg.get("prompt", "")
        max_txt_len = cfg.get("max_txt_len", 32)

        apply_lemmatizer = cfg.get("apply_lemmatizer", False)

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            num_query_token=num_query_token,
            opt_model=opt_model,
            prompt=prompt,
            max_txt_len=max_txt_len,
            apply_lemmatizer=apply_lemmatizer,
        )
        model.load_checkpoint_from_config(cfg)

        return model
