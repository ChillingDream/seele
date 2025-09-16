import numpy as np
import ray
from collections import defaultdict
import lmfit

from verl import DataProto


def avg_y_for_same_x(X, Y):
    """
    Average Y values for the same X values.
    """
    y_dict = defaultdict(list)
    for x, y in zip(X, Y):
        y_dict[x].append(y)
    new_Y = []
    for x in X:
        new_Y.append(np.mean(y_dict[x]))
    return new_Y

def regularize_y(X, Y):
    if isinstance(Y, list):
        Y = np.array(Y)
    Y = np.clip(Y, 1e-3, 1 - 1e-3)
    offset = [0]
    for i in range(1, len(X)):
        if X[i] == X[i - 1]:
            offset.append(offset[-1])
        else:
            offset.append(offset[-1] + 1)
    return Y + np.array(offset) / (offset[-1] + 1) * 1e-4

@ray.remote
def fit_model(X, Y, func):
    indices = np.argsort(X)
    X = [X[i] for i in indices]
    Y = [Y[i] for i in indices]

    # edge case handling
    if not np.isclose(X[-1], 1):
        X.append(1)
        Y.append(1)
    if not np.isclose(X[0], 0):
        X.insert(0, 0)
        Y.insert(0, 0)
    
    # ensure the monotonicity of Y
    for i in range(1, len(Y)):
        if Y[i] < Y[i - 1]:
            Y[i] = Y[i - 1]
    
    model = lmfit.Model(func)
    params = model.make_params(
        alpha=dict(value=5, min=-50, max=50),
        mu=dict(value=0.5, min=-2, max=2),
        b=dict(value=0, min=0, max=1)
    )
    result = model.fit(
        Y, params, x=X,
        method='trf',
        fit_kws={'tol': 1e-3},
        max_nfev=2000
    )
    return result.best_values, Y, X


def find_best_x_index(last_X, X):
    """
    Find the index of the element in last_X that is farthest to any element in X.
    """
    assert len(last_X) > 0, "last_X must not be empty"
    max_dist = -1
    best_index = 0
    X = np.array(X)
    for i, x in enumerate(last_X):
        dist = np.abs(x - X).max()
        if dist > max_dist:
            max_dist = dist
            best_index = i
    return best_index


class SeeleHintManager:
    def __init__(self, correct_reward_threshold, target_acc=0.25, hint_tolerance=-1):
        self.correct_reward_threshold = correct_reward_threshold
        self.cum_batch = None
        self.batches = []
        self.turn_acc = defaultdict(list)
        self.hint_prop = defaultdict(list)
        self.target_acc = target_acc
        self.hint_tolerance = hint_tolerance
    
    def add_batch(self, new_batch):
        new_batch_indices = set(new_batch.non_tensor_batch["index"])
        prompt_index2metric_vals = defaultdict(list)

        for index, score_tensor in zip(new_batch.non_tensor_batch["index"], new_batch.batch["token_level_scores"]):
            prompt_index2metric_vals[index].append(score_tensor.sum(-1).numpy())
        seen_indices = set()
        for index, hint_length, hint_start_indices in zip(new_batch.non_tensor_batch["index"], new_batch.non_tensor_batch["hint_length"], new_batch.non_tensor_batch["hint_start_indices"]):
            if index in seen_indices:
                continue
            seen_indices.add(index)
            if len(hint_start_indices) <= 1:
                self.hint_prop[index].append(0.0)
                continue
            self.hint_prop[index].append(hint_length / (len(hint_start_indices) - 1))

        all_correct_indices = []
        all_wrong_indices = []
        paritial_correct_indices = []
        acc_records = []
        for index in new_batch_indices:
            acc = np.mean(np.array(prompt_index2metric_vals[index]) >= self.correct_reward_threshold)
            self.turn_acc[index].append(acc)
            acc_records.append(acc)
            if acc > 0.99:
                all_correct_indices.append(index)
            elif acc < 0.01:
                all_wrong_indices.append(index)
            else:
                paritial_correct_indices.append(index)
        
        self.batches.append(new_batch)
        
        return all_correct_indices, all_wrong_indices, paritial_correct_indices, np.mean(acc_records) if acc_records else 0

    def update_hint_length(self, gen_data: DataProto, source_data: DataProto, dataset, correct_indices, wrong_indices, paritial_correct_indices, set_dataset):
        assert len(correct_indices) + len(wrong_indices) + len(paritial_correct_indices) == len(source_data)

        def get_batch_indices(data, sample_indices):
            indices = []
            for i, index in enumerate(data.non_tensor_batch["index"]):
                if index in sample_indices:
                    indices.append(i)
            return indices

        paritial_correct_data = gen_data.select_idxs(get_batch_indices(gen_data, paritial_correct_indices))
        
        if dataset.config.hinting.enable:
            def S_func(x, alpha, mu, b):
                return (1 - b) / (1 + np.exp(-alpha * (x - mu))) + b
            
            def inverse_S_func(y, alpha, mu, b):
                return mu - np.log((1 - b) / (y - b) - 1) / alpha
            
            def prop2length(prop, n_total, best_values):
                # select S_func(length) closest to target_acc from floor and ceiling of prop * n_total
                floor_length = int(np.floor(prop * n_total))
                ceiling_length = int(np.ceil(prop * n_total))
                if floor_length < 0:
                    return 0
                if ceiling_length >= n_total:
                    return n_total - 1
                floor_value = S_func(floor_length / n_total, **best_values)
                ceiling_value = S_func(ceiling_length / n_total, **best_values)
                if np.abs(floor_value - self.target_acc) < np.abs(ceiling_value - self.target_acc):
                    return floor_length
                else:
                    return ceiling_length

            fit_model_futures = []

            source_data_non_tensor = source_data.non_tensor_batch
            unique_indices = set()
            unique_indices_list = []
            last_hint_prop = []
            last_turn_acc = []
            for i in range(len(source_data)):
                index = source_data_non_tensor["index"][i]
                X = self.hint_prop[index]
                Y = avg_y_for_same_x(self.hint_prop[index], self.turn_acc[index])
                last_hint_prop.append(X)
                last_turn_acc.append(Y)
                if index in unique_indices:
                    continue

                unique_indices.add(index)
                unique_indices_list.append(index)
                n_acc = len(Y)
                if n_acc <= 1 and len(source_data_non_tensor["last_hint_prop"][i]) > 0:
                    last_X = source_data_non_tensor["last_hint_prop"][i]
                    last_Y = source_data_non_tensor["last_turn_acc"][i]
                    farthest_index = find_best_x_index(last_X, X)
                    # if the last X is already in X, we do need to add it to avoid conflicted y
                    for x in X:
                        if np.isclose(x, last_X[farthest_index]):
                            break
                    else:
                        X = X + [last_X[farthest_index]]
                        Y = Y + [last_Y[farthest_index]]
                fit_model_futures.append(fit_model.remote(X, regularize_y(X, Y), S_func))

            fit_results = ray.get(fit_model_futures)
            fit_results = {index: fit_results[i] for i, index in enumerate(unique_indices_list)}

            for i in range(len(source_data)):
                best_values, processed_acc, X = fit_results[source_data_non_tensor["index"][i]]
                if max(processed_acc[0], best_values['b']) >= self.target_acc:
                    prop = 0
                elif processed_acc[-1] <= self.target_acc:
                    prop = 1
                else:
                    prop = inverse_S_func(self.target_acc, **best_values)

                hint_length = prop2length(prop, len(source_data_non_tensor["hint_start_indices"][i]) - 1, best_values)
                source_data_non_tensor["hint_length"][i] = hint_length   
            
            if set_dataset:
                dataset.set_hint_length(
                    source_data_non_tensor["index"],
                    source_data_non_tensor["hint_length"],
                    last_hint_prop,
                    last_turn_acc
                )

        return paritial_correct_data, source_data
    
    def get_cum_batch(self):
        cum_batch = DataProto.concat(self.batches)
        shuffle_indices = np.random.permutation(len(cum_batch))
        cum_batch.reorder(shuffle_indices)
        del self.batches
        return cum_batch
