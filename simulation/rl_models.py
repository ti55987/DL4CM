from utils.simulate_utils import (
    choose_different_array,
    action_softmax,
)
import pandas as pd
import numpy as np
import random


class PRL:
    """Probabilistic reversal-learning agent: Q-learning with forgetting.

    The agent keeps a Q-value for every (stimulus, action) pair. It learns with
    separate learning rates for rewarded and unrewarded outcomes, updates the
    unchosen actions counterfactually, forgets toward the uniform value
    (``phi``), prefers to repeat its previous action (``stickiness``), and
    occasionally picks a random action (``eps``).

    Args:
        beta: Softmax inverse temperature. Larger values give more
            deterministic choices.
        pval: Probability that feedback is valid, i.e. that the reward equals
            whether the chosen action was correct.
        id: Agent identifier, written to the ``agentid`` column of the output.
        phi: Forgetting rate in [0, 1]. Each trial every Q-value moves this
            fraction of the way back to 1 / num_actions.
        stickiness: Value bonus added to the previously chosen action before
            the softmax. Negative values make the agent avoid repeating.
        bias: Multiplier applied to the negative learning rate, so the
            learning rate after an unrewarded outcome is ``neg_alpha * bias``.
        eps: Probability of choosing uniformly at random (lapse noise).
    """

    def __init__(
        self,
        beta,
        pval,
        id,
        phi=0,
        stickiness=0.0,
        bias=1,
        eps=0.0,
    ):
        self.alphas = [0, 0]
        self.bias = bias
        self.beta = beta  # softmax temperature
        self.phi = phi
        self.pval = pval
        self.id = id
        self.__Q = {}
        self.mapping = {}
        self.stickiness = stickiness
        self.eps = eps

    def init_model(self, alpha, neg_alpha, stimuli, actions, mapping):
        """Reset the agent for a new block.

        Sets the learning rates and the set of possible correct mappings, and
        resets every Q-value to 1 / num_actions.

        Args:
            alpha: Learning rate after a rewarded outcome.
            neg_alpha: Learning rate after an unrewarded outcome, before it is
                scaled by ``bias``.
            stimuli: Iterable of the stimulus ids shown in this block.
            actions: Iterable of the available action ids.
            mapping: Sequence of valid mappings. Each mapping is a tuple that
                gives the correct action for each stimulus. One of them is
                chosen as the correct mapping in ``simulate_block``.
        """
        self.alphas = [neg_alpha * self.bias, alpha]
        actions = set(actions)
        stimuli = set(stimuli)
        self.num_actions = len(actions)
        self.mapping = mapping
        self.random_action = 1.0 / self.num_actions
        self.__Q = {}
        for st in stimuli:
            self.__Q[st] = {ac: self.random_action for ac in actions}

    def simulate_block(self, num_trials, stimuli, min_switch):
        """Simulate one block of the task.

        A correct mapping is drawn at random. After the agent has collected
        ``min_switch`` plus a random 0 to 5 rewards, the correct mapping
        switches to a different one, and the following trial is flagged in
        ``isswitch``.

        Args:
            num_trials: Number of trials in the block.
            stimuli: Stimulus shown on each trial, indexable by trial number.
            min_switch: Minimum cumulative reward before the correct mapping
                can switch.

        Returns:
            A DataFrame with one row per trial. Per-trial columns are
            ``actions``, ``stimuli``, ``correct_actions``, ``rewards``,
            ``trials``, ``isswitch``, ``iscorrectaction`` and ``rpe_history``.
            The agent parameters are repeated on every row: ``alpha`` (rewarded
            learning rate), ``neg_alpha`` (unrewarded learning rate, already
            scaled by ``bias``), ``bias``, ``beta``, ``phi``, ``stickiness``,
            ``agentid`` and ``eps``.
        """
        data = {
            "actions": [],
            "stimuli": [],
            "correct_actions": [],
            "rewards": [],
            "trials": list(range(num_trials)),
            "isswitch": [0] * num_trials,
            "iscorrectaction": [],
            "rpe_history": [],
        }
        correct_mapping = random.choice(self.mapping)
        # the number of correct trials required for the correct action to switch
        currLength = min_switch + random.randint(0, 5)
        currCum = 0  # initialize cumulative reward
        previous_action = -1
        for i in range(num_trials):
            s = stimuli[i]
            ac, r = self.select_action(s, correct_mapping[s], previous_action)
            rpe, _ = self.update_values(s, ac, r)

            data["stimuli"].append(s)
            data["rpe_history"].append(rpe)
            data["actions"].append(ac)
            data["rewards"].append(r)
            data["correct_actions"].append(correct_mapping[s])
            data["iscorrectaction"].append(int(ac == correct_mapping[s]))
            previous_action = ac
            currCum = currCum + r  # update cumulative reward
            # check for the counter of the trials required to switch correct actions
            if (r == 1) and (currCum >= currLength):
                correct_mapping = choose_different_array(self.mapping, correct_mapping)
                currLength = min_switch + random.randint(0, 5)
                currCum = 0
                if i < num_trials - 1:
                    data["isswitch"][i + 1] = 1

        data = pd.DataFrame(data)
        data["alpha"] = self.alphas[1]
        data["neg_alpha"] = self.alphas[0]
        data["bias"] = self.bias
        data["beta"] = self.beta
        data["phi"] = self.phi
        data["stickiness"] = self.stickiness
        data["agentid"] = self.id
        data["eps"] = self.eps

        return data

    def select_action(self, st, correct_action, previous_action=-1):
        """Sample an action for a stimulus and generate the feedback.

        Args:
            st: Stimulus id.
            correct_action: The correct action for this stimulus.
            previous_action: Action chosen on the previous trial, or -1 if
                there is none (for example on the first trial of a block).

        Returns:
            A tuple ``(action, reward)``. The reward is 1 for a correct action
            and 0 otherwise, and is flipped with probability ``1 - pval``.
        """
        pi = self.get_policy(st, previous_action)
        ac = np.random.choice(
            self.num_actions, p=pi
        )  # select the action using the probab

        correct = 1 if ac == correct_action else 0

        ran_val = random.random()
        if ran_val < self.pval:  # reward with p probability
            reward = correct
        else:
            reward = 1 - correct

        return ac, reward

    def update_values(self, st, ac, reward):
        """Update the Q-values after one trial.

        First, every Q-value for every stimulus decays toward 1 / num_actions
        at rate ``phi``. Then the chosen action moves toward the reward with
        the learning rate that matches the outcome. Each unchosen action for
        the same stimulus is updated counterfactually, toward ``1 - reward``,
        with the same learning rate.

        Args:
            st: Stimulus id shown on this trial.
            ac: Action chosen.
            reward: Feedback received, 0 or 1.

        Returns:
            A tuple ``(rpe, rpe_unchosen)``: the reward prediction error of the
            chosen action and of the last unchosen action that was updated.
        """
        # Forgetting - fix to case with different Q/W
        for s, action_to_prob in self.__Q.items():
            for a in action_to_prob.keys():
                # same thing as WM = WM + forget (1/n - WM)
                self.__Q[s][a] = (1.0 - self.phi) * self.__Q[s][
                    a
                ] + self.phi * self.random_action

        rpe = reward - self.__Q[st][ac]
        alpha = self.alphas[reward]
        # Q updates
        self.__Q[st][ac] = self.__Q[st][ac] + alpha * rpe

        # action that's not selected (for counterfactual learning)
        for x in list(np.arange(self.num_actions)):
            if x == ac:
                continue

            rpe_unchosen = (1 - reward) - self.__Q[st][
                x
            ]  # RPE for the unselected action
            self.__Q[st][x] += alpha * rpe_unchosen

        return rpe, rpe_unchosen

    def get_policy(self, stimulus, previous_action=-1):
        """Return the choice probabilities for a stimulus.

        The previous action gets a ``stickiness`` bonus, the Q-values go
        through a softmax with inverse temperature ``beta``, and the result is
        mixed with a uniform distribution using ``eps``.

        Args:
            stimulus: Stimulus id.
            previous_action: Action chosen on the previous trial, or -1 to
                skip the stickiness bonus.

        Returns:
            A list with the probability of each action. It sums to 1.
        """
        Q_st = self.__Q[stimulus].copy()
        if previous_action != -1:
            Q_st[previous_action] = Q_st[previous_action] + self.stickiness

        pi_v = action_softmax(Q_st, self.beta)

        # Undirected noise
        n_a = len(pi_v)
        pi = [(1.0 - self.eps) * pi_v[ac] + self.eps / n_a for ac in range(n_a)]

        return pi
