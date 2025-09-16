# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint

import numpy as np
import ray
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.ray_trainer import AdvantageEstimator, RayPPOTrainer, _timer, apply_kl_penalty, compute_advantage
from verl.utils.model import compute_position_id_with_mask

from seele.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
    summary_metrics
)

from seele.hint_manager import SeeleHintManager

def compute_response_mask(data: DataProto):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def remove_unused_hint(gen_batch: DataProto, pad_token_id, remove_all, shift_hint_to_response, max_response_length):
    if shift_hint_to_response:
        hint_mask = torch.zeros((gen_batch.batch.shape[0], max_response_length), device=gen_batch.batch["attention_mask"].device)
    else:
        hint_mask = gen_batch.batch["attention_mask"].clone()
    hint_slice_prop = []
    for i in range(len(gen_batch.batch)):
        hint_start_indices = gen_batch.non_tensor_batch["hint_start_indices"][i]
        hint_length = gen_batch.non_tensor_batch["hint_length"][i] if not remove_all else 0
        offset = hint_start_indices[-1] - hint_start_indices[hint_length]
        gen_batch.batch["attention_mask"][i] = torch.cat(
            [torch.zeros((offset,), device=gen_batch.batch["attention_mask"].device),
             gen_batch.batch["attention_mask"][i][:hint_start_indices[hint_length]]],
            dim=-1
        )
        gen_batch.batch["input_ids"][i] = torch.cat(
            [torch.full((offset,), pad_token_id, device=gen_batch.batch["input_ids"].device),
             gen_batch.batch["input_ids"][i][:hint_start_indices[hint_length]]],
            dim=-1
        )
        gen_batch.batch["position_ids"][i] = compute_position_id_with_mask(gen_batch.batch["attention_mask"][i])
        if hint_length == 0:
            hint_mask[i].zero_()
        elif shift_hint_to_response:
            hint_mask[i][:hint_start_indices[hint_length] - hint_start_indices[0]] = 1
        else:
            hint_mask[i][:hint_start_indices[0] - hint_start_indices[hint_length]] = 0

        hint_slice_prop.append(hint_length / (len(gen_batch.non_tensor_batch["hint_start_indices"][i]) - 1) if len(gen_batch.non_tensor_batch["hint_start_indices"][i]) > 1 else 0.0)
    
    return gen_batch, hint_mask, hint_slice_prop


def shift_hint_to_response(gen_batch: DataProto, pad_token_id):
    """
    Shift the hint to the response part of the batch.
    This is used for the hinting task where the hint is provided in the response part.
    """
    for i in range(len(gen_batch.batch)):
        hint_start_indices = gen_batch.non_tensor_batch["hint_start_indices"][i]
        offset = hint_start_indices[gen_batch.non_tensor_batch["hint_length"][i]] - hint_start_indices[0]
        if offset == 0:
            continue
        gen_batch.batch["responses"][i] = torch.cat(
            [
                gen_batch.batch["prompts"][i][-offset:],
                gen_batch.batch["responses"][i][:-offset]
            ],
            dim=-1
        )
        gen_batch.batch["attention_mask"][i] = torch.cat(
            [
                torch.zeros((offset,), device=gen_batch.batch["attention_mask"].device),
                gen_batch.batch["attention_mask"][i][:-offset]
            ],
            dim=-1
        )
        gen_batch.batch["input_ids"][i] = torch.cat(
            [
                torch.full((offset,), pad_token_id, device=gen_batch.batch["input_ids"].device),
                gen_batch.batch["input_ids"][i][:-offset]
            ],
            dim=-1
        )
        gen_batch.batch["prompts"][i] = torch.cat(
            [
                torch.full((offset,), pad_token_id, device=gen_batch.batch["prompts"].device),
                gen_batch.batch["prompts"][i][:-offset]
            ],
        )
        gen_batch.batch["position_ids"][i] = compute_position_id_with_mask(gen_batch.batch["attention_mask"][i])
    
    return gen_batch


def filter_batch(batch: DataProto, correct_reward_threshold: float, batch_mutiple_of_n: int):
    prompt_index2metric_vals = defaultdict(list)
    for index, score_tensor in zip(batch.non_tensor_batch["index"], batch.batch["token_level_scores"]):
        prompt_index2metric_vals[index].append(score_tensor.sum(-1).numpy())
    
    all_correct_num = 0
    all_wrong_num = 0
    paritial_correct_indices = []
    for index in prompt_index2metric_vals:
        if np.min(prompt_index2metric_vals[index]) >= correct_reward_threshold:
            all_correct_num += 1
        elif np.max(prompt_index2metric_vals[index]) < correct_reward_threshold:
            all_wrong_num += 1
        if np.std(prompt_index2metric_vals[index]) > 1e-6:
            paritial_correct_indices.append(index)

    filtered_indices = []
    for i, index in enumerate(batch.non_tensor_batch["index"]):
        if index in paritial_correct_indices:
            filtered_indices.append(i)
    
    all_correct_ratio = all_correct_num / len(prompt_index2metric_vals)
    all_wrong_ratio = all_wrong_num / len(prompt_index2metric_vals)

    batch = batch.select_idxs(filtered_indices)

    n_batch = len(batch)
    batch = batch.select_idxs(np.arange(n_batch % batch_mutiple_of_n, n_batch))
    
    return batch, all_correct_ratio, all_wrong_ratio


class RaySeeleTrainer(RayPPOTrainer):
    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        max_acc = 0
        n_rollout = self.config.actor_rollout_ref.rollout.n // self.config.algorithm.rollout_repeat
        rollout_repeat_n = self.config.algorithm.rollout_repeat

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["uid", "index"]
                if "full_hint_mask" in batch.batch:
                    batch_keys_to_pop.append("full_hint_mask")
                if "raw_prompt_ids" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt_ids")
                if "multi_modal_inputs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.extend(["multi_modal_data", "multi_modal_inputs"])
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")

                if 'hint_start_indices' in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("hint_start_indices")
                if 'hint_length' in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("hint_length")
                if 'last_hint_prop' in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("last_hint_prop")
                if 'last_turn_acc' in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("last_turn_acc")

                batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)

                is_last_step = self.global_steps >= self.total_training_steps
                if self.global_steps in self.config.algorithm.rollout_turn_change_steps:
                    if rollout_repeat_n > 1:
                        n_rollout *= 2
                        rollout_repeat_n //= 2
                    else:
                        print(f"WARNING! rollout_repeat_n is 1, cannot change n_rollout to {n_rollout * 2} and rollout_repeat_n to {rollout_repeat_n // 2}.")
                metrics["actor/rollout_n"] = n_rollout
                metrics["actor/rollout_repeat_n"] = rollout_repeat_n

                # create hint manager
                hint_manager = SeeleHintManager(
                    correct_reward_threshold=self.config.algorithm.correct_reward_threshold,
                    target_acc=self.config.algorithm.target_acc,
                )

                with _timer("step", timing_raw):
                    new_batch = deepcopy(batch)
                    hint_metrics = defaultdict(list)
                    for gen_iter in range(rollout_repeat_n):
                        next_batch = deepcopy(new_batch)
                        gen_batch = new_batch.pop(
                            batch_keys=batch_keys_to_pop,
                            non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                        )
                        # apply hint mask
                        gen_batch, hint_mask, hint_slice_prop = remove_unused_hint(
                            gen_batch,
                            self.tokenizer.pad_token_id,
                            remove_all=rollout_repeat_n == 1,
                            shift_hint_to_response=self.config.algorithm.shift_hint_to_response,
                            max_response_length=self.config.data.max_response_length,
                        )
                        new_batch.batch["hint_mask"] = hint_mask
                        hint_metrics["hint_slice_prop"].extend(hint_slice_prop)
                        # generate a batch
                        with _timer("gen", timing_raw):
                            if not self.async_rollout_mode:
                                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch, n=n_rollout)
                            else:
                                self.async_rollout_manager.wake_up()
                                gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch, n=n_rollout)
                                self.async_rollout_manager.sleep()
                            if self.config.algorithm.shift_hint_to_response:
                                gen_batch_output = shift_hint_to_response(gen_batch_output, self.tokenizer.pad_token_id)

                        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                            with _timer("gen_max", timing_raw):
                                gen_baseline_batch = deepcopy(gen_batch)
                                gen_baseline_batch.meta_info["do_sample"] = False
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                                new_batch = new_batch.union(gen_baseline_output)
                                reward_baseline_tensor = self.reward_fn(new_batch)
                                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                                new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                                new_batch.batch["reward_baselines"] = reward_baseline_tensor

                                del gen_baseline_batch, gen_baseline_output

                        # repeat to align with repeated responses in rollout
                        new_batch = new_batch.repeat(repeat_times=n_rollout, interleave=True)
                        new_batch = new_batch.union(gen_batch_output)

                        new_batch.batch["response_mask"] = compute_response_mask(new_batch)
                        # balance the number of valid tokens on each dp rank.
                        # Note that this breaks the order of data inside the batch.
                        # Please take care when you implement group based adv computation such as GRPO and rloo
                        if self.config.trainer.balance_batch:
                            self._balance_batch(new_batch, metrics=metrics)

                        # compute global_valid tokens
                        new_batch.meta_info["global_token_num"] = torch.sum(new_batch.batch["attention_mask"], dim=-1).tolist()

                        with _timer("reward", timing_raw):
                            # compute reward model score
                            if self.use_rm:
                                reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                                new_batch = new_batch.union(reward_tensor)

                            if self.config.reward_model.launch_reward_fn_async:
                                future_reward = compute_reward_async.remote(new_batch, self.config, self.tokenizer)
                            else:
                                reward_tensor, reward_extra_infos_dict = compute_reward(new_batch, self.reward_fn)
                            # we combine with rule-based rm
                            reward_extra_infos_dict: dict[str, list]
                            if self.config.reward_model.launch_reward_fn_async:
                                reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                            new_batch.batch["token_level_scores"] = reward_tensor

                            if reward_extra_infos_dict:
                                new_batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
                        
                        with _timer("hint_update", timing_raw):
                            all_correct_indices, all_wrong_indices, paritial_correct_indices, avg_turn_acc = hint_manager.add_batch(new_batch)
                            partial_correct_batch, next_batch = hint_manager.update_hint_length(
                                gen_data=new_batch,
                                source_data=next_batch,
                                dataset=self.train_dataloader.dataset,
                                correct_indices=all_correct_indices,
                                wrong_indices=all_wrong_indices,
                                paritial_correct_indices=paritial_correct_indices,
                                set_dataset=gen_iter == rollout_repeat_n - 1  # only set dataset in the last iteration,
                            )
                            metrics[f"turn_acc/turn{gen_iter + 1}@mean"] = avg_turn_acc

                        #cur_batch = new_batch if self.config.algorithm.shift_hint_to_response else partial_correct_batch
                        new_batch = next_batch

                    cum_batch = hint_manager.get_cum_batch()
                    batch_size_before = len(cum_batch)
                    batch, all_correct_ratio, all_wrong_ratio = filter_batch(
                        cum_batch,
                        self.config.algorithm.correct_reward_threshold,
                        self.config.trainer.n_gpus_per_node,
                    )
                    metrics["actor/all_correct_ratio"] = all_correct_ratio
                    metrics["actor/all_wrong_ratio"] = all_wrong_ratio
                    metrics.update(summary_metrics(hint_metrics))
                    print(f'{len(batch)}/{batch_size_before} samples in this batch')

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            if self.config.actor_rollout_ref.actor.kl_loss_type.startswith("full"):
                                ref_log_prob = self.ref_policy_wg.compute_ref_full_logprob(batch)
                            else:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # compute advantages, executed on the driver process

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=n_rollout * rollout_repeat_n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                        )

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    # validate
                    new_best = False
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)
                        acc = [v for k, v in val_metrics.items() if 'mean@1' in k][0]
                        if acc > max_acc:
                            max_acc = acc
                            new_best = True
                            print(f'Best validation accuracy: {max_acc}')

                    if self.config.trainer.save_freq < 0 or is_last_step or new_best or self.global_steps % self.config.trainer.save_freq == 0:
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1