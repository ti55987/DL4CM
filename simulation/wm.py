import numpy as np
from utils.simulate_utils import generate_beta_with_diff_means_sim_vars


def generate_wm_parameters(n_agents, default_params={}):
    """Sample parameters for agents of the WM (working memory) model.

    The WM agent updates its values in a single step (``alpha`` is fixed at 1)
    and differs between agents in forgetting, stickiness, asymmetric learning
    (``bias``) and lapse noise (``eps``).

    Args:
        n_agents: Number of agents to sample.
        default_params: Not used. The fixed values are set inside the function.

    Returns:
        A list of ``n_agents`` dicts with the keys ``alpha`` (1), ``phi`` (0 to
        0.6, mean 0.1), ``stickiness`` (-1 to 1), ``beta`` (1.25), ``bias`` (0
        to 1) and ``eps`` (0 to 1, mean 0.1). Pass each dict as ``params_dist``
        to ``simulate_agent``.
    """
    default_params = {
        "alpha": 1,
        "beta": 1.25,
    }

    mean = 0.1
    var = 0.01  # Variance of both distributions
    phi_dist, _, _, _, _, _ = generate_beta_with_diff_means_sim_vars(
        mean, mean, var, n_agents, 0, 0.6
    )
    eps_dist, _, _, _, _, _ = generate_beta_with_diff_means_sim_vars(
        mean, mean, var, n_agents, 0, 1
    )
    sticky_dist = np.random.uniform(-1, 1, n_agents)
    bias_dist = np.random.uniform(0, 1, n_agents)
    return [{
        "alpha": default_params["alpha"],
        "phi": phi_dist[i],
        "stickiness": sticky_dist[i],
        "beta": default_params["beta"],
        "bias": bias_dist[i],
        "eps": eps_dist[i],
    } for i in range(n_agents)]
