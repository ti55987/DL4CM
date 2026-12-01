import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Concatenate
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from tensorflow import one_hot


class ParameterNormalizer:
    """Normalize model parameters per parameter and map them back afterward.

    Each parameter gets its own normalization method, set in
    ``normalization_configs`` (see ``__init__``). Call ``fit_transform`` on the
    training parameters, ``transform`` on validation or test parameters, and
    ``inverse_transform`` to return network predictions to the original scale.
    """

    def __init__(self, normalization_configs):
        """
        normalization_configs: dict defining how to normalize each parameter
        {
            'param_name': {
                'method': 'standard', 'minmax', 'log_standard', or 'custom',
                'range': (min, max),  # original range
                'target_range': (min, max),  # desired range after normalization
                'is_skewed': bool
            }
        }
        """
        self.configs = normalization_configs
        self.scalers = {}
        self.fitted = False

    def fit_transform(self, parameter_dict):
        """Fit normalizers and transform parameters"""
        normalized_params = {}

        for param_name, values in parameter_dict.items():
            config = self.configs[param_name]
            values = np.array(values).reshape(-1, 1)

            if config["method"] == "standard":
                scaler = StandardScaler()
                normalized_values = scaler.fit_transform(values)

            elif config["method"] == "minmax":
                target_range = config.get("target_range", (0, 1))
                scaler = MinMaxScaler(feature_range=target_range)
                normalized_values = scaler.fit_transform(values)

            elif config["method"] == "log_standard":
                # For skewed data: log transform then standardize
                epsilon = config.get("epsilon", 1e-8)
                log_values = np.log(values + epsilon)
                scaler = StandardScaler()
                normalized_values = scaler.fit_transform(log_values)

            elif config["method"] == "custom":
                # Custom normalization function
                norm_func = config["norm_func"]
                normalized_values = norm_func(values)
                scaler = None

            else:
                # No normalization
                normalized_values = values
                scaler = None

            self.scalers[param_name] = scaler
            normalized_params[param_name] = normalized_values.flatten()

        self.fitted = True
        return normalized_params

    def transform(self, parameter_dict):
        """Transform using fitted normalizers"""
        if not self.fitted:
            raise ValueError("Must call fit_transform first")

        normalized_params = {}
        for param_name, values in parameter_dict.items():
            values = np.array(values).reshape(-1, 1)
            config = self.configs[param_name]
            scaler = self.scalers[param_name]

            if config["method"] == "log_standard" and scaler:
                epsilon = config.get("epsilon", 1e-8)
                log_values = np.log(values + epsilon)
                normalized_values = scaler.transform(log_values)
            elif scaler:
                normalized_values = scaler.transform(values)
            else:
                normalized_values = values

            normalized_params[param_name] = normalized_values.flatten()

        return normalized_params

    def inverse_transform(self, normalized_dict):
        """Convert normalized predictions back to original scale"""
        original_params = {}

        for param_name, values in normalized_dict.items():
            values = np.array(values).reshape(-1, 1)
            config = self.configs[param_name]
            scaler = self.scalers[param_name]

            if config["method"] == "log_standard" and scaler:
                standardized_values = scaler.inverse_transform(values)
                epsilon = config.get("epsilon", 1e-8)
                original_values = np.exp(standardized_values) - epsilon
            elif scaler:
                original_values = scaler.inverse_transform(values)
            else:
                original_values = values

            original_params[param_name] = original_values.flatten()

        return original_params


def get_labels(data, parameters):
    """Collect one label per agent for each parameter.

    Args:
        data: DataFrame with an ``agentid`` column and one column per
            parameter. A parameter is constant for an agent, so its mean over
            the agent's rows is its value.
        parameters: Names of the parameter columns to extract.

    Returns:
        A dict that maps each parameter name to an array of shape
        ``(n_agents, 1)``. Agents are in sorted ``agentid`` order.
    """
    name_to_labels = {}
    for l in parameters:
        name_to_labels[l] = data.groupby("agentid")[l].agg(["mean"]).to_numpy()

    return name_to_labels


def get_condition_aware_labels(data, shared_parameters, conditioned_parameters):
    """Collect per-agent labels, with a separate label per condition for some.

    Args:
        data: DataFrame with ``agentid`` and ``condition`` columns plus one
            column per parameter.
        shared_parameters: Parameters that are the same in every condition.
        conditioned_parameters: Parameters that can differ by condition. Each
            must be constant within an agent's condition, otherwise its label
            is missing (NaN) for that agent.

    Returns:
        A dict of arrays of shape ``(n_agents, 1)``. Shared parameters keep
        their name. Each conditioned parameter ``p`` gets one entry per
        condition, named ``p0``, ``p1``, and so on. Conditions are assumed to
        be numbered from 0.
    """
    name_to_labels = get_labels(data, shared_parameters)

    grouped = data.groupby(["agentid", "condition"])
    # Extract unique values for each parameter in the list
    unique_values = grouped.apply(
        lambda x: pd.Series(
            {
                param: x[param].unique()[0]
                for param in conditioned_parameters
                if len(x[param].unique()) == 1
            }
        )
    ).reset_index()

    num_conditions = data.condition.nunique()
    for i in range(num_conditions):
        cond_values = unique_values[unique_values.condition == i]
        for p in conditioned_parameters:
            name_to_labels[p + str(i)] = cond_values[p].to_numpy().reshape(-1, 1)

    return name_to_labels


# Recovery helper functions
def recover_parameter(prediction, scaler):
    """Convert one parameter's normalized predictions to the original scale.

    Args:
        prediction: Array of shape ``(n_agents,)`` with normalized predictions.
        scaler: The fitted scaler that normalized this parameter's labels.

    Returns:
        An array of shape ``(n_agents,)`` on the original scale.
    """
    estimated = prediction.reshape(prediction.shape[0], 1)
    return scaler.inverse_transform(estimated)[:, 0]


def get_recovered_parameters(name_to_scaler, name_to_true_parms, prediction):
    """Pair each true parameter with the network's recovered estimate.

    Args:
        name_to_scaler: Dict of fitted scalers from ``normalize_train_labels``.
        name_to_true_parms: Dict of true labels, as returned by ``get_labels``.
        prediction: Network output of shape ``(n_agents, n_parameters)``. Its
            columns must follow the alphabetical order of the parameter names,
            which is the order ``normalize_train_labels`` uses.

    Returns:
        A DataFrame with one row per agent and two columns per parameter:
        ``true_<name>`` and ``dl_<name>`` (the network's estimate).
    """
    from collections import defaultdict

    sorted_label_names = list(name_to_true_parms.keys())
    sorted_label_names.sort()
    param_all_test = defaultdict(list)
    idx = 0
    for l in sorted_label_names:
        k = f"true_{l}"
        param_all_test[k] = name_to_true_parms[l][:, 0]

        k = f"dl_{l}"
        param_all_test[k] = recover_parameter(prediction[:, idx], name_to_scaler[l])
        idx += 1

    return pd.DataFrame(param_all_test)


def normalize_train_labels(name_to_labels: dict):
    """Standardize the training labels and fit one scaler per parameter.

    Args:
        name_to_labels: Dict of arrays of shape ``(n_agents, 1)``, as returned
            by ``get_labels``.

    Returns:
        A tuple ``(labels, name_to_scaler)``. ``labels`` has shape
        ``(n_agents, n_parameters)`` with the columns in alphabetical order of
        the parameter names. ``name_to_scaler`` maps each name to its fitted
        ``StandardScaler``.
    """
    names = list(name_to_labels.keys())
    names.sort()

    normalized_labels = []
    name_to_scaler = {}
    for name in names:
        scaler = StandardScaler()
        normalized_labels.append(scaler.fit_transform(name_to_labels[name]))
        name_to_scaler[name] = scaler

    return np.concatenate(normalized_labels, axis=-1), name_to_scaler


def normalize_val_labels(name_to_labels: dict, name_to_scaler: dict):
    """Standardize validation or test labels with scalers fitted on training data.

    Args:
        name_to_labels: Dict of arrays of shape ``(n_agents, 1)``.
        name_to_scaler: Scalers returned by ``normalize_train_labels``.

    Returns:
        An array of shape ``(n_agents, n_parameters)`` with the columns in
        alphabetical order of the parameter names, matching the training labels.
    """
    names = list(name_to_labels.keys())
    names.sort()

    normalized_labels = []
    for name in names:
        scaler = name_to_scaler[name]
        normalized_labels.append(scaler.transform(name_to_labels[name]))

    return np.concatenate(normalized_labels, axis=-1)


def concat_blocks(f):
    """Merge the block and trial axes into one long sequence per agent.

    Args:
        f: Tensor of shape ``(n_agent, n_block, n_trial, n_feature)``.

    Returns:
        A tensor of shape ``(n_agent, n_block * n_trial, n_feature)``.
    """
    n_a, n_b, n_t, n_d = f.shape
    return tf.reshape(f, [n_a, n_b * n_t, n_d])


def get_block_features(data):
    """Build reward and one-hot action features, organized by block.

    The rows of ``data`` must be ordered by agent, then block, then trial, and
    every agent must have the same number of blocks and trials.

    Args:
        data: DataFrame with ``agentid``, ``block_no``, ``trials``,
            ``actions`` and ``rewards`` columns.

    Returns:
        A tensor of shape ``(n_agent, n_block, n_trial, 1 + n_actions)``. The
        first feature is the reward, and the rest are the one-hot action.
    """
    n_agent = len(data["agentid"].unique())
    n_trial = len(data["trials"].unique())
    n_block = len(data["block_no"].unique())
    action = (
        data["actions"].to_numpy().astype(np.int32).reshape((n_agent, n_block, n_trial))
    )
    reward = (
        data["rewards"]
        .to_numpy()
        .astype(np.float64)
        .reshape((n_agent, n_block, n_trial))
    )

    n_action = len(data["actions"].unique())
    action_onehot = to_categorical(action, n_action)

    return Concatenate(axis=3)(
        [reward[:, :, :, np.newaxis], action_onehot]
    )  # stimuli_onehot


def extract_features_blockless(
    data, input_list, onehot_coding_features=[], block_col="block_no"
):
    """Stack the chosen columns into one input sequence per agent.

    The blocks of an agent are joined into a single sequence. The rows must
    already be in the order you want the network to see, grouped by agent, and
    every agent must have the same number of trials. Columns are cast to
    integers, so fractional values are truncated.

    Args:
        data: DataFrame with an ``agentid`` column, a ``trials`` column, the
            block column and every column in ``input_list``.
        input_list: Names of the feature columns, in the order they should
            appear in the output.
        onehot_coding_features: Names from ``input_list`` to one-hot encode.
            Each one is replaced by one channel per category, in the same
            position.
        block_col: Name of the block column.

    Returns:
        An array of shape ``(n_agent, n_trials_per_agent, n_features)``, where
        ``n_trials_per_agent`` adds up the trials of all blocks.
    """
    from sklearn.preprocessing import OneHotEncoder

    agentids = data.agentid.unique()
    n_block = data[block_col].nunique()

    one_agent = data[data.agentid == agentids[0]]
    num_trials_per_agent = 0
    for b in range(n_block):
        num_trials_per_agent += one_agent[one_agent[block_col] == b].trials.nunique()

    encoder = OneHotEncoder(
        sparse_output=False, handle_unknown="ignore"
    )  # sparse=False for numpy array

    n_agent = len(agentids)
    features = []
    for key in input_list:
        if key in onehot_coding_features:
            # Reshape actions for one-hot encoding
            actions = data[key].to_numpy().astype(np.int64).reshape(-1, 1)
            # Fit and transform using OneHotEncoder
            encoded_actions = encoder.fit_transform(actions)
            # Reshape to (n_agent, num_trials_per_agent, n_actions)
            n_actions = encoded_actions.shape[1]
            one_hot_reshaped = encoded_actions.reshape(
                (n_agent, num_trials_per_agent, n_actions)
            )
            # Add each one-hot dimension as a separate feature
            for action_idx in range(n_actions):
                action_feature = one_hot_reshaped[:, :, action_idx]
                features.append(action_feature)
            # features.append(encoded_actions)
        else:
            f = (
                data[key]
                .to_numpy()
                .astype(np.int64)
                .reshape((n_agent, num_trials_per_agent))
            )
            features.append(f)

    return np.stack(features, axis=-1)


def extract_features(data, input_list, block_col="block_no"):
    """Stack the chosen columns into an array that keeps the block structure.

    The rows must be ordered by agent, then block, then trial, with the same
    number of trials in every block. Columns are cast to integers.

    Args:
        data: DataFrame with ``agentid`` and ``trials`` columns and every
            column in ``input_list``.
        input_list: Names of the feature columns.
        block_col: Name of the block column. If ``data`` has no such column,
            the data is treated as a single block per agent.

    Returns:
        An array of shape ``(n_agent, n_block, n_trial, n_features)``, or
        ``(n_agent, n_trial, n_features)`` when there is no block column.
    """
    n_agent = len(data["agentid"].unique())
    n_trial = len(data["trials"].unique())

    features = []
    if block_col in data.columns:
        n_block = len(data[block_col].unique())
        for key in input_list:
            f = (
                data[key]
                .to_numpy()
                .astype(np.int64)
                .reshape((n_agent, n_block, n_trial))
            )
            features.append(f)
    else:
        for key in input_list:
            f = data[key].to_numpy().astype(np.int64).reshape((n_agent, n_trial))
            features.append(f)

    return np.stack(features, axis=-1)


def get_block_onehot_features(data, input_list):
    """One-hot encode categorical columns and organize them by block.

    The rows must be ordered by agent, then block, then trial. Every distinct
    value in a column becomes one channel.

    Args:
        data: DataFrame with ``agentid``, ``block_no`` and ``trials`` columns
            and every column in ``input_list``.
        input_list: Names of the categorical columns to encode.

    Returns:
        A tensor of shape ``(n_agent, n_block, n_trial, n_channels)``, where
        ``n_channels`` is the total number of distinct values across the
        listed columns.
    """
    n_agent = len(data["agentid"].unique())
    n_trial = len(data["trials"].unique())
    n_block = len(data["block_no"].unique())
    features = []
    for key in input_list:
        input = data[key].to_numpy()
        unique_input = np.unique(input)

        cat_map = {item: i for i, item in enumerate(unique_input)}
        input_cat = [cat_map[s] for s in input]
        input_cat = (
            np.array(input_cat).astype(np.int32).reshape((n_agent, n_block, n_trial))
        )
        features.append(one_hot(input_cat, len(unique_input)))

    return np.concatenate(features, axis=-1)


def cut_block_data(block_data):
    """Cuts block_data into multiple arrays based on is_switch.

    Args:
      block_data: A pandas DataFrame containing block data.

    Returns:
      A list of arrays, where each array contains data from a single run.
    """

    # Get the indices of the switch trials.
    switch_indices = block_data.index[block_data["isswitch"] == 1].tolist()

    # Add the start and end indices of the block.
    switch_indices = [0] + switch_indices + [len(block_data)]

    # Create a list of arrays, where each array contains data from a single run.
    runs = []
    for i in range(len(switch_indices) - 1):
        start_index = switch_indices[i]
        end_index = switch_indices[i + 1]
        runs.append(block_data.iloc[start_index:end_index])

    return runs


def get_stimuli_iter_acc_vectorized(data):
    """Number each presentation of a stimulus within a stretch of trials.

    ``stim_iter`` is 1 the first time a stimulus appears in ``data`` and
    increases by 1 each time the same stimulus appears again.

    Args:
        data: DataFrame for one agent and block (or one run between switches),
            in trial order, with ``stimuli``, ``iscorrectaction``,
            ``condition``, ``actions`` and ``trials`` columns.

    Returns:
        A dict of lists, one value per row: ``stim_iter``, ``stimuli``,
        ``rewards``, ``condition``, ``actions`` and ``trials``. Note that
        ``rewards`` holds ``iscorrectaction`` (whether the chosen action was
        correct), not the reward the agent received.
    """
    # Create a Series of stimulus counts

    # Initialize the count dictionary
    iteration_count = {}
    stim_iter_values = []
    # Calculate stim_iter values (this is the only part that needs iteration)
    for stim in data.stimuli:
        if stim not in iteration_count:
            iteration_count[stim] = 1
        else:
            iteration_count[stim] += 1
        stim_iter_values.append(iteration_count[stim])

    # Create a dictionary with all the data
    return {
        "stim_iter": stim_iter_values,
        "stimuli": data.stimuli.tolist(),
        "rewards": data.iscorrectaction.tolist(),
        "condition": data.condition.tolist(),
        "actions": data.actions.tolist(),
        "trials": data.trials.tolist(),
    }


def get_iter_acc_without_switches(train_df):
    """
    Process training data to calculate stimulus iteration accuracy.

    Args:
        train_df: DataFrame containing training data

    Returns:
        DataFrame with processed iteration accuracy data
    """
    # Process the data using DataFrames for each block
    result_dfs = []

    for (agent_id, block_no), block_data in train_df.groupby(["agentid", "block_no"]):
        # Reset index for consistent processing
        block_data = block_data.reset_index(drop=True)

        # Process this block's data
        block_results = get_stimuli_iter_acc_vectorized(block_data)

        # Skip empty results
        if not block_results or not any(len(v) > 0 for v in block_results.values()):
            continue

        # Convert to DataFrame and add metadata
        block_df = pd.DataFrame(block_results)
        block_df["agentid"] = agent_id
        block_df["block_no"] = block_no

        # Get set_size - assuming it's constant within a block
        if "set_size" in block_df.columns and len(block_data) > 0:
            block_df["set_size"] = block_data.set_size.iloc[0]

        # Add to results
        result_dfs.append(block_df)

    # Combine all results
    return pd.concat(result_dfs, ignore_index=True) if result_dfs else pd.DataFrame()


def get_iter_acc_with_switches(train_df):
    """Compute stimulus iterations when the correct mapping switches in a block.

    Each block is cut into runs at the trials flagged in ``isswitch``, and
    ``stim_iter`` restarts at 1 in every run. Use
    ``get_iter_acc_without_switches`` when the data has no switches.

    Args:
        train_df: DataFrame with ``agentid``, ``block_no``, ``isswitch``,
            ``trials``, ``stimuli``, ``iscorrectaction``, ``condition`` and
            ``actions`` columns. ``set_size`` is optional and defaults to 6.

    Returns:
        A DataFrame with one row per trial, ordered by agent, then block, then
        trial, and the columns ``stim_iter``, ``rewards``, ``block_no``,
        ``condition``, ``agentid``, ``isswitch``, ``set_size``, ``trials``,
        ``actions`` and ``stimuli``. ``rewards`` holds ``iscorrectaction``.
        The index is new (0 to n-1), so attach other columns from the input
        by position, for example with ``.to_list()``.
    """
    iter_acc = {
        "stim_iter": [],
        "rewards": [],
        "block_no": [],
        "condition": [],
        "agentid": [],
        "isswitch": [],
        "set_size": [],
        "trials": [],
        "actions": [],
        "stimuli": [],
    }

    # Group data by agentid and block_no to avoid repeated filtering
    for (agent_id, block_no), block_data in train_df.groupby(["agentid", "block_no"]):
        block_data = block_data.reset_index(drop=True)  # Reset index once per group

        for run_data in cut_block_data(block_data):
            block_results = get_stimuli_iter_acc_vectorized(run_data)

            # Extend lists with computed results
            for key in ["stim_iter", "rewards", "condition", "stimuli", "actions"]:
                iter_acc[key].extend(block_results[key])

            for key in ["trials", "isswitch"]:
                iter_acc[key].extend(run_data[key].tolist())

        # Extend agent, block, and set_size info
        block_size = len(block_data)
        iter_acc["agentid"].extend([agent_id] * block_size)
        iter_acc["block_no"].extend([block_no] * block_size)
        iter_acc["set_size"].extend(
            block_data["set_size"].tolist()
            if "set_size" in block_data.columns
            else [6] * block_size
        )

    return pd.DataFrame(iter_acc)


def get_stimulus_iteration_array(data, key="stimulus"):
    """Count how many times each stimulus has appeared so far.

    Args:
        data: DataFrame in trial order.
        key: Name of the stimulus column.

    Returns:
        A list with one value per row. It is 1 for the first appearance of a
        stimulus, 2 for the second, and so on.
    """
    iteration_count = {}
    iteration_array = []
    for stim in data[key]:
        if stim not in iteration_count:
            iteration_count[stim] = 1
        else:
            iteration_count[stim] += 1

        iteration_array.append(iteration_count[stim])

    return iteration_array


def get_stimulus_iteration(all_agent_data, key="stimulus"):
    """Count stimulus appearances separately for each agent.

    The counts continue across an agent's blocks and do not reset between them.

    Args:
        all_agent_data: DataFrame in trial order with an ``agentid`` column.
        key: Name of the stimulus column.

    Returns:
        A list ordered by agent id, then by row order within each agent. It
        matches the rows of ``all_agent_data`` only when that frame is sorted
        by agent.
    """
    iteration_array = []
    for _, a_data in all_agent_data.groupby("agentid"):
        iteration_array.extend(get_stimulus_iteration_array(a_data, key))

    return iteration_array
