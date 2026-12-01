import pandas as pd

def read_data(f):
  """Read an experiment CSV file and standardize its column names.

  Renames ``id`` to ``agentid`` and ``trial`` to ``trials`` when those columns
  are missing. Always sets ``isswitch`` to 1 on rows where ``trials`` is 1 and
  to 0 elsewhere, which overwrites any existing ``isswitch`` column. This
  assumes trials are numbered from 1.

  Args:
    f: Path to the CSV file.

  Returns:
    A DataFrame with the standardized columns.
  """
  data = pd.read_csv(f)
  if 'agentid' not in data:
    data = data.rename(columns={"id": "agentid"})
  if 'trials' not in data:
    data = data.rename(columns={'trial': 'trials'})

  data['isswitch'] = data['trials'].apply(lambda x: 1 if x == 1 else 0)
  return data


def get_last_correct_trial(df):
  """Find, for each trial, the last earlier trial of that stimulus that was rewarded.

  Args:
    df: DataFrame for a single agent and block, in trial order, with
      ``stimuli``, ``rewards`` and ``trials`` columns.

  Returns:
    A list with one entry per row: the trial number of the most recent earlier
    trial with the same stimulus and ``rewards == 1``, or None if there is none.
  """
  correct_trial_map = {}
  last_correct_trial = []
  for _, row in df.iterrows():
      s = row.stimuli
      if s in correct_trial_map:
          last_correct_trial.append(correct_trial_map[s])
      else:
          last_correct_trial.append(None)

      if row.rewards == 1:
          correct_trial_map[s] = int(row.trials)

  return last_correct_trial


def get_last_stimuli_trial(df):
    """Find, for each trial, the trial where the same stimulus last appeared.

    Args:
        df: DataFrame for a single agent and block, in trial order, with
            ``trials`` and ``stimuli`` columns.

    Returns:
        An array with one entry per row: the trial number of the previous
        presentation of that stimulus, or NaN for its first presentation.
    """
    # Create a copy of the dataframe with trials and stimuli
    temp_df = df[["trials", "stimuli"]].copy()
    # Group by stimuli and shift trials to get previous trial number
    temp_df["last_trial"] = temp_df.groupby("stimuli")["trials"].shift(1)
    return temp_df["last_trial"].values