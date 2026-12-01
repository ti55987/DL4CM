import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
import pandas as pd
import seaborn as sns

def get_all_agents_rmse(y_true, y_pred, squared: bool=False):
  """Compute the prediction error of each agent separately.

  Args:
    y_true: Sequence with one array of true values per agent.
    y_pred: Sequence with one array of predicted values per agent, in the
      same agent order as ``y_true``.
    squared: If False (default), return the RMSE. If True, return the MSE.

  Returns:
    A list with one error value per agent.
  """
  all_mse = []
  for a, pred in enumerate(y_pred):
    mse = mean_squared_error(y_true[a], pred, squared=squared)
    all_mse.append(mse)

  return all_mse

def get_model_frequency(recovered_params):
    """Count how often each model wins model comparison, by AIC and by BIC.

    For every agent, the fitted model with the lowest AIC (and, separately,
    the lowest BIC) is the winner. Tied models each count once.

    Args:
        recovered_params: DataFrame with one row per agent and fitted model,
            with the columns ``data_model`` (the model that generated the
            data), ``fit_model``, ``id`` (agent), ``aic`` and ``bic``.

    Returns:
        A DataFrame with the columns ``data_model``, ``fit_model``, ``type``
        (``"aic"`` or ``"bic"``) and ``frequency`` (number of winning agents).
    """
    aic_model_frequency = {'data_model': [], 'fit_model': [], 'frequency': [], 'type': []}
    for (data_model, id), df in recovered_params.groupby(['data_model', 'id']):
        # Find the best fit model with lowest AIC for this agent
        for matrix_name in ['aic', 'bic']:
            best_models = df.loc[df[matrix_name] == df[matrix_name].min()]['fit_model']
            aic_model_frequency['data_model'].extend([data_model] * len(best_models))
            aic_model_frequency['fit_model'].extend(best_models)
            aic_model_frequency['frequency'].extend([1] * len(best_models))
            aic_model_frequency['type'].extend([matrix_name] * len(best_models))

    aic_model_frequency = pd.DataFrame(aic_model_frequency).groupby(['data_model', 'fit_model', 'type']).sum().reset_index()
    return aic_model_frequency

def plot_delta_aic_bic(recovered_params, matrix_name, ax, normalize=True, vmin=None, vmax=None):
    """Draw a heatmap of mean AIC or BIC for each data model and fitted model.

    Args:
        recovered_params: DataFrame with ``data_model`` and ``fit_model``
            columns and a column named ``matrix_name``.
        matrix_name: Column to plot, for example ``"aic"`` or ``"bic"``.
        ax: Matplotlib axes to draw on.
        normalize: If True, subtract the lowest value in each row, so the
            best-fitting model for each data model shows 0 (a delta value).
        vmin: Lower limit of the color scale.
        vmax: Upper limit of the color scale.

    Returns:
        The axes with the heatmap. Rows are data models and columns are
        fitted models.
    """
    # Lower AIC values indicate better fit, so we'll use the mean AIC for each data_model/fit_model combination
    confusion_matrix = recovered_params.pivot_table(
        values=matrix_name,
        index="data_model",  # Changed to data_model for y-axis
        columns="fit_model",  # Changed to fit_model for x-axis
        aggfunc="mean",
    )

    # We can also create a normalized version where the best model for each data type has value 1.0
    # This makes it easier to see which model fits best for each data type
    if normalize:
        normalized_confusion = confusion_matrix.copy()
        for row in normalized_confusion.index:
            min_aic = normalized_confusion.loc[row].min()
            normalized_confusion.loc[row] = normalized_confusion.loc[row] - min_aic

        confusion_matrix = normalized_confusion

    ax = sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt=".1f",
        cmap="viridis_r" if matrix_name.startswith("aic") else "Greys",
        linewidths=0.5,
        ax=ax,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(f"Mean ($\\Delta$ {matrix_name})")
    ax.set_xlabel("Fit Model")
    ax.set_ylabel("Data Model")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    return ax

def plot_confusion_matrix(data, matrix_name, ax):
    """Draw a model-recovery confusion matrix from win counts.

    Counts are normalized within each row, so each cell is the share of that
    data model's agents that were best fit by the column's model.

    Args:
        data: DataFrame from ``get_model_frequency``, restricted to one
            criterion (for example ``type == "aic"``). Otherwise the AIC and
            BIC counts are added together.
        matrix_name: Title of the plot.
        ax: Matplotlib axes to draw on.

    Returns:
        The axes with the heatmap. Rows are the true data-generating models
        and columns are the selected models.
    """
    confusion_matrix_freq = data.pivot_table(
        values='frequency',
        index='data_model',
        columns='fit_model',
        aggfunc='sum'
    )
    # Normalize the confusion matrix by rows (convert to percentages)
    confusion_matrix_norm = confusion_matrix_freq.copy()
    for row in confusion_matrix_norm.index:
        row_sum = confusion_matrix_norm.loc[row].sum()
        if row_sum > 0:  # Avoid division by zero
            confusion_matrix_norm.loc[row] = confusion_matrix_norm.loc[row] / row_sum

    # Plot the frequency-based confusion matrix
    ax = sns.heatmap(
        confusion_matrix_norm,
        annot=True,
        fmt='.2f',  # Use integer format for frequency counts
        cmap='Blues',
        linewidths=0.5,
        cbar_kws={'label': 'Frequency'},
        ax=ax
    )
    ax.set_title(matrix_name)
    ax.set_xlabel('Selected Model (Best Fit)')
    ax.set_ylabel('True Data-Generating Model')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    return ax

def add_corr_scores(ax, y_true, y_pred):
  """Print R^2 and Pearson's r in the top-left corner of a plot.

  Args:
    ax: Matplotlib axes to annotate.
    y_true: True values.
    y_pred: Predicted values, in the same order.

  Returns:
    The annotated axes.
  """
  r2 = r2_score(y_true, y_pred)
  ax.text(
      0.1,
      0.95,
      "$R^2$ = {:.3f}".format(r2),
      horizontalalignment="left",
      verticalalignment="center",
      color='black',
      fontweight='heavy',
      transform=ax.transAxes,
      size=9,
  )

  corr = np.corrcoef(y_true, y_pred)[0, 1]
  ax.text(
      0.1,
      0.9,
      "$r$ = {:.3f}".format(corr),
      horizontalalignment="left",
      verticalalignment="center",
      color='black',
      transform=ax.transAxes,
      size=9,
  )

  return ax


def analyze_switch(subdata, num_pre_switch_trials, num_post_switch_trials):
    """Analyzes switch trials in the data and computes accuracy around switch points.

    Args:
        subdata: A pandas DataFrame containing the data with 'isswitch' and 'iscorrectaction' columns.
        num_pre_switch_trials: Number of trials to consider before each switch.
        num_post_switch_trials: Number of trials to consider after each switch.

    Returns:
        A numpy array representing the mean accuracy around switch points.
    """
    # Reset index once for each group
    subdata = subdata.reset_index(drop=True)
    grouped = subdata.groupby(['block_no'])
    valid_switch_indices = []
    for (block_no), block_data in grouped:
        switch_indices = block_data.index[block_data['isswitch'] == 1].tolist()
        first, last = block_data.index[0], block_data.index[-1]
        # Identify indices of switch trials
        # switch_indices = [index for index, is_switch in enumerate(subdata['isswitch']) if is_switch]

        # Filter switch indices to ensure enough post-switch trials
        valid_switch_indices.extend([index for index in switch_indices
                                     if (index <= last - num_post_switch_trials) & (index > first)])

    if len(valid_switch_indices) == 0:
        print("No valid switch trials found.")
        return []

    #print(valid_switch_indices)
    # Convert correctness to integer array
    correctness = subdata['correct'].astype(int).to_numpy()
    # Initialize an array to store accuracy around each switch
    all_switch_accuracy = np.full((len(valid_switch_indices), num_pre_switch_trials + num_post_switch_trials), np.nan)

    # Calculate accuracy for each valid switch
    for i, switch_index in enumerate(valid_switch_indices):
        trial_range = np.arange(switch_index - num_pre_switch_trials, switch_index + num_post_switch_trials)
        all_switch_accuracy[i] = correctness[trial_range]

    # Compute the mean accuracy across all switches
    mean_accuracy = np.nanmean(all_switch_accuracy, axis=0)

    return mean_accuracy
