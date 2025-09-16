# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import logging
import os
import re
from collections import defaultdict
from typing import List, Optional, Union

import datasets
from datasets import Value, Sequence
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

import verl.utils.torch_functional as verl_F

from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import pad_sequence_to_length

logger = logging.getLogger(__name__)


def tokenize_and_postprocess_hint_data(prompt: str,
                                  tokenizer: PreTrainedTokenizer,
                                  max_length: int,
                                  pad_token_id: int,
                                  left_pad=True,
                                  truncation='error',
                                  hint_prompt=""):
    """
    input_data is the output from tokenizer.
    """
    assert truncation in ['left', 'right', 'error']

    input_data = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)

    input_ids = input_data['input_ids']
    attention_mask = input_data['attention_mask']

    hint_length = 0
    hint_ids = torch.tensor([[]], dtype=torch.long)

    if hint_prompt != "":
        hint = tokenizer(hint_prompt, return_tensors='pt', add_special_tokens=False)
        hint_ids = hint['input_ids']
        input_ids = torch.cat([input_ids, hint_ids], dim=-1)
        attention_mask = torch.cat([attention_mask, hint['attention_mask']], dim=-1)
        hint_length = hint_ids.shape[-1]
    
    hint_mask = torch.zeros_like(attention_mask)
    hint_mask[:, -hint_length:] = 1

    assert input_ids.ndim == 2

    sequence_length = input_ids.shape[-1]
    if sequence_length < max_length:
        input_ids = pad_sequence_to_length(input_ids,
                                           max_seq_len=max_length,
                                           pad_token_id=pad_token_id,
                                           left_pad=left_pad)
        attention_mask = pad_sequence_to_length(attention_mask,
                                                max_seq_len=max_length,
                                                pad_token_id=0,
                                                left_pad=left_pad)
        hint_mask = pad_sequence_to_length(hint_mask,
                                           max_seq_len=max_length,
                                           pad_token_id=0,
                                           left_pad=left_pad)
    elif sequence_length > max_length:
        if truncation == 'left':
            # actually, left truncation may not be reasonable
            input_ids = input_ids[:, -max_length:]
            attention_mask = attention_mask[:, -max_length:]
            hint_mask = hint_mask[:, -max_length:]
        elif truncation == 'right':
            input_ids = input_ids[:, :max_length]
            attention_mask = attention_mask[:, :max_length]
            hint_mask = hint_mask[:, :max_length]
        elif truncation == 'error':
            raise NotImplementedError(f'{sequence_length=} is larger than {max_length=}')
        else:
            raise NotImplementedError(f'Unknown truncation method {truncation}')

    return input_ids, attention_mask, hint_ids, hint_mask


def hint_join(hints, sep=' '):
    s = ''
    for i, hint in enumerate(hints):
        if len(s) > 0 and not re.search(r'((\\)+n|\n| )$', s) and not re.match(r'(\\)+n|\n| +', hint):
            s += sep + hint
        else:
            s += hint
    return s


def get_data_sep(x):
    if x["data_source"] == "deepmath":
        return "\n"
    else:
        return " "


class RLHFSeeleDataset(RLHFDataset):
    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        # add index column
        self.dataframe = self.dataframe.add_column("index", list(range(len(self.dataframe))))

        if not self.is_eval and self.config.hinting.enable:
            def merge_whitespace(x):
                new_hint = []
                for hint in x["hint"]:
                    if hint.strip() == '':
                        new_hint[-1] += hint
                    else:
                        new_hint.append(hint)

                for i in range(len(new_hint) - 1):
                    ws = re.search(r' +$', new_hint[i])
                    if ws is not None:
                        new_hint[i + 1] = ws.group(0) + new_hint[i + 1]
                        new_hint[i] = new_hint[i][:ws.start()]
                    new_hint[i + 1] = re.sub(r'^ {2,}', ' ', new_hint[i + 1])

                return {"hint": new_hint}

            self.dataframe = self.dataframe.map(
                merge_whitespace,
                num_proc=self.num_workers * 2,
                desc="Merging whitespace in hints",
            )

            def add_hint_length(x):
                if not self.config.hinting.enable:
                    x["hint_length"] = 0
                    return x

                messages = x[self.prompt_key]
                prompt = self.build_prompt(messages)
                prompt_length = len(self.tokenizer.encode(prompt, add_special_tokens=False))
                assert prompt_length < self.max_prompt_length, f"Prompt length {prompt_length} is longer than {self.max_prompt_length}."

                hints = x["hint"]
                while True:
                    hint_length = len(self.tokenizer.encode(hint_join(hints, get_data_sep(x)), add_special_tokens=False))
                    if prompt_length + hint_length >= self.max_prompt_length:
                        hints.pop()
                    elif self.config.get("shift_hint_to_response", False) and hint_length >= self.config.max_response_length:
                        hints.pop()
                    else:
                        break
                x["hint_length"] = len(hints) - 1
                x["hint"] = hints
                x["last_hint_prop"] = []
                x["last_turn_acc"] = []
                return x

            self.dataframe = self.dataframe.map(
                add_hint_length,
                num_proc=self.num_workers,
                desc="Adding hint_length columns",
            )
        
            new_features = self.dataframe.features.copy()
            new_features["hint_length"] = Value("int64")
            new_features["last_hint_prop"] = Sequence(Value("float64"))
            new_features["last_turn_acc"] = Sequence(Value("float64"))
            self.dataframe = self.dataframe.cast(new_features)

        print(f"dataset len: {len(self.dataframe)}")

        # filter out too long prompts
        if self.filter_overlong_prompts:
            tokenizer = self.tokenizer
            prompt_key = self.prompt_key
            if self.config.apply_template:
                filter_func = lambda doc: len(tokenizer.apply_chat_template(doc[prompt_key], add_generation_prompt=True)) <= self.max_prompt_length
            else:
                filter_func = lambda doc: len(tokenizer(doc[prompt_key][0]["content"], add_special_tokens=False).input_ids) <= self.max_prompt_length
            self.dataframe = self.dataframe.filter(
                filter_func,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
            )

            print(f"filter dataset len: {len(self.dataframe)}")
    
    def build_prompt(self, messages):
        if self.config.apply_template:
            if self.processor is not None:
                raise NotImplementedError
            else:
                prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=False, continue_final_message=True, tokenize=False)
        else:
            prompt = '\n'.join(m["content"] for m in messages)
        return prompt

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict: dict = self.dataframe[item]
        messages = self._build_messages(row_dict)

        if "hint" in row_dict.keys() and not self.is_eval and self.config.hinting.enable:
            hints = row_dict.pop("hint")
        else:
            hints = None

        prompt = self.build_prompt(messages)
        input_ids, attention_mask, _, _ = tokenize_and_postprocess_hint_data(
            prompt=prompt,
            tokenizer=self.tokenizer,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
            hint_prompt=hint_join(hints, sep=get_data_sep(row_dict)) if hints is not None else "",
        )
        if self.config.get("use_full_sft", False) and hints is not None:
            hint_input_ids, hint_attention_mask, _, full_hint_mask = tokenize_and_postprocess_hint_data(
                prompt=prompt,
                tokenizer=self.tokenizer,
                max_length=self.max_prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=True,
                truncation=self.truncation,
                hint_prompt=hint_join(hints, sep=get_data_sep(row_dict))
            )
            hint_position_ids = compute_position_id_with_mask(hint_attention_mask)
            row_dict["hint_input_ids"] = hint_input_ids[0]
            row_dict["hint_attention_mask"] = hint_attention_mask[0]
            row_dict["hint_position_ids"] = hint_position_ids[0]
            row_dict["full_hint_mask"] = full_hint_mask[0]

        if not self.is_eval and self.config.hinting.enable:
            question_length = len(self.tokenizer.encode(prompt, add_special_tokens=False))
            hint_length = len(self.tokenizer.encode(hint_join(hints, sep=get_data_sep(row_dict)), add_special_tokens=False))
            hint_start_indices = [self.max_prompt_length]
            for hint in reversed(hints):
                hint_start_indices.append(
                    hint_start_indices[-1] - len(self.tokenizer.encode(hint, add_special_tokens=False))
                )
            hint_start_indices = list(reversed(hint_start_indices))
            if hint_start_indices[0] != self.max_prompt_length - hint_length:
                print(hints, hint_start_indices[0], self.max_prompt_length - hint_length, hint_start_indices)
                raise ValueError(f"Hint start offset {hint_start_indices[0] - question_length} is not 0, please check the hints.")
        else:
            hint_start_indices = [self.max_prompt_length]

        position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]
        row_dict["hint_start_indices"] = hint_start_indices

        tools_kwargs = row_dict.get("extra_info", {}).get("tools_kwargs", {})
        need_tools_kwargs = row_dict.get("extra_info", {}).get("need_tools_kwargs", self.need_tools_kwargs)
        if need_tools_kwargs and not tools_kwargs:
            logger.warning("tools_kwargs is empty for index {}, data source: {}", row_dict["index"], row_dict["data_source"])
        row_dict["tools_kwargs"] = tools_kwargs
        return row_dict

    def set_hint_length(self, indices, hint_lengths, last_hint_prop=None, last_turn_acc=None):
        """
        Set hint_length for a subset of data.
        """
        if not self.config.hinting.enable:
            raise ValueError("Hinting is not enabled in the configuration.")

        if len(indices) != len(hint_lengths):
            raise ValueError("Length of indices and hint_lengths must be the same.")

        if hint_lengths is None:
            hint_lengths = [None] * len(indices)

        def set_hint_length(example, length, hint_prop, turn_acc):
            if length is not None:
                example["hint_length"] = length
            if hint_prop is not None:
                example["last_hint_prop"] = hint_prop
            if turn_acc is not None:
                example["last_turn_acc"] = turn_acc
            return example

        idx2length = {idx: length for idx, length in zip(indices, hint_lengths)}
        if last_hint_prop is None:
            idx2hint_prop = {}
            idx2turn_acc = {}
        else:
            if len(last_hint_prop) != len(indices) or len(last_turn_acc) != len(indices):
                raise ValueError("Length of last_hint_prop and last_turn_acc must match the length of indices.")
            idx2hint_prop = {idx: prop for idx, prop in zip(indices, last_hint_prop)}
            idx2turn_acc = {idx: acc for idx, acc in zip(indices, last_turn_acc)}
        
        self.dataframe = self.dataframe.map(
            lambda x, idx: set_hint_length(
                x,
                idx2length.get(idx, None),
                idx2hint_prop.get(idx, None),
                idx2turn_acc.get(idx, None)
            ),
            with_indices=True,
            num_proc=self.num_workers,
            desc="Setting hint length",
        )
