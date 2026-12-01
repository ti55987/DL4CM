import random
import numpy as np
import pandas as pd
from simulation.rl_models import PRL
from utils.simulate_utils import generate_valid_mappings
from utils.data_utils import get_last_stimuli_trial


def simulate_agent(
    a,
    pval,
    num_blocks,
    num_stimuli_list,
    min_switches,
    iter_per_stimuli,
    num_actions,
    all_seq,
    params_dist={},
):
    """Simulate one agent over all blocks of the task.

    Half of the blocks are assigned to each of two conditions, in a shuffled
    order. The conditions can differ in set size, in how often the correct
    mapping switches, and (optionally) in the learning rate.

    Args:
        a: Agent id, written to the ``agentid`` column.
        pval: Probability that feedback is valid.
        num_blocks: Total number of blocks. Must be even.
        num_stimuli_list: Number of stimuli (set size) for condition 0 and
            condition 1, for example ``[6, 6]``.
        min_switches: Minimum cumulative reward before the correct mapping can
            switch, for condition 0 and condition 1.
        iter_per_stimuli: Number of presentations of each stimulus per block.
            A block has ``num_stimuli * iter_per_stimuli`` trials.
        num_actions: Number of available actions.
        all_seq: Stimulus sequences for this agent, one per block, so that
            ``all_seq[block_no]`` gives the stimulus on each trial.
        params_dist: Dict of the agent's parameters. Required keys are
            ``beta``, ``phi``, ``stickiness``, ``bias`` and ``eps``, plus
            either ``alpha`` or both ``alpha0`` and ``alpha1`` (a learning
            rate per condition). ``neg_alpha`` is optional and defaults to the
            rewarded learning rate. ``beta`` is multiplied by 20 before it is
            passed to the agent.

    Returns:
        A DataFrame with one row per trial, concatenated across blocks. It has
        the columns from ``PRL.simulate_block`` and these additions:
        ``delay_since_last_stimuli`` (trials since the same stimulus last
        appeared, 0 for its first appearance), ``block_no``, ``condition``,
        ``set_size``, and ``alpha0`` and ``alpha1`` when they were given.
    """
    agent = PRL(
        beta=params_dist["beta"] * 20,
        pval=pval,
        id=a,
        phi=params_dist["phi"],
        stickiness=params_dist["stickiness"],
        bias=params_dist["bias"],
        eps=params_dist["eps"],
    )

    half_block_no = int(num_blocks / 2)
    conditions = [0] * half_block_no + [1] * half_block_no
    random.shuffle(conditions)
    cond_alpha = {
        0: params_dist["alpha"] if "alpha" in params_dist else params_dist["alpha0"],
        1: params_dist["alpha"] if "alpha" in params_dist else params_dist["alpha1"],
    }
    agent_data_list = []
    for block_no in range(num_blocks):
        cond = conditions[block_no]
        num_stimuli = num_stimuli_list[cond]
        min_switch = min_switches[cond]
        mappings = generate_valid_mappings(num_stimuli, num_actions)
        num_trials = num_stimuli * iter_per_stimuli

        agent.init_model(
            alpha=cond_alpha[cond],
            neg_alpha=(
                params_dist["neg_alpha"]
                if "neg_alpha" in params_dist
                else cond_alpha[cond]
            ),
            stimuli=np.arange(num_stimuli),
            actions=np.arange(num_actions),
            mapping=mappings,
        )
        data = agent.simulate_block(
            num_trials=num_trials, stimuli=all_seq[block_no], min_switch=min_switch
        )
   
        data["delay_since_last_stimuli"] = data["trials"] - pd.Series(
            get_last_stimuli_trial(data)
        )
        data["delay_since_last_stimuli"] = (
            data["delay_since_last_stimuli"].fillna(0).astype(int)
        )
        data["block_no"] = [block_no] * num_trials
        data["condition"] = [cond] * num_trials
        data["set_size"] = [num_stimuli] * num_trials
        if 'alpha0' in params_dist:
            data["alpha0"] = [params_dist["alpha0"]] * num_trials
        if 'alpha1' in params_dist:
            data["alpha1"] = [params_dist["alpha1"]] * num_trials
        
        agent_data_list.append(data)

    return pd.concat(agent_data_list)


