import numpy as np
from utils.simulate_utils import generate_beta_with_diff_means_sim_vars

def generate_rlf_parameters(n_agents, default_params={}):
    """Sample parameters for agents of the RLF (RL with forgetting) model.

    ``alpha``, ``beta`` and ``stickiness`` are drawn uniformly, and ``phi``
    from a beta distribution. ``bias`` and ``eps`` are fixed, so the model
    has no asymmetric learning and no lapse noise.

    Args:
        n_agents: Number of agents to sample.
        default_params: Not used. The fixed values are set inside the function.

    Returns:
        A list of ``n_agents`` dicts with the keys ``alpha`` (0.2 to 0.8),
        ``phi`` (0 to 0.6, mean 0.1), ``stickiness`` (-1 to 1), ``beta``
        (0.2 to 0.8), ``bias`` (1) and ``eps`` (0). Pass each dict as
        ``params_dist`` to ``simulate_agent``.
    """
    default_params = {
        "bias": 1,
        "eps": 0,
    }    

    mean = 0.1
    var = 0.01  # Variance of both distributions
    phi_dist, _, _, _, _, _ = generate_beta_with_diff_means_sim_vars(
        mean, mean, var, n_agents, 0, 0.6
    )

    alpha_dist = np.random.uniform(0.2, 0.8, n_agents)
    # for testing agents, use smaller range of sticky_dist to align with real participants behavior
    sticky_dist = np.random.uniform(
        -1, 1, n_agents
    )  
    beta_dist = np.random.uniform(0.2, 0.8, n_agents)    

    return [
        {"alpha": alpha_dist[i],
        "phi": phi_dist[i],
        "stickiness": sticky_dist[i],
        "beta": beta_dist[i],
        "bias": default_params["bias"],
        "eps": default_params["eps"],
    } for i in range(n_agents)]   