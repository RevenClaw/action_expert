"""Load pi05_libero (or a tiny random stand-in for testing without a GPU)."""
import dataclasses
import pathlib

import jax
import numpy as np
from openpi import transforms
from openpi.policies import policy as openpi_policy
from openpi.policies import policy_config
from openpi.shared import normalize
from openpi.training import config as openpi_config

from server.download import CHECKPOINT, TOKENIZER, fetch

SAMPLES = pathlib.Path(__file__).parent / "samples" / "requests.npz"


def load(num_steps=10, max_token_len=None, dummy=False):
    """num_steps: denoising steps per request. max_token_len: text length incl. padding (openpi's default is 200)."""
    config = openpi_config.get_config("pi05_libero")
    changes = {}
    if max_token_len:
        changes["max_token_len"] = max_token_len
    if dummy:
        changes.update(paligemma_variant="dummy", action_expert_variant="dummy")
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, **changes))
    sample_kwargs = {"num_steps": num_steps}
    fetch(TOKENIZER)
    if not dummy:
        return policy_config.create_trained_policy(config, fetch(CHECKPOINT), sample_kwargs=sample_kwargs)

    # Same input and output processing as the real policy, but random weights and no scaling.
    data = config.data.create(config.assets_dirs, config.model)
    unit = lambda n: normalize.NormStats(mean=np.zeros(n), std=np.ones(n), q01=-np.ones(n), q99=np.ones(n))
    stats = {"state": unit(8), "actions": unit(7)}
    return openpi_policy.Policy(
        config.model.create(jax.random.key(0)),
        transforms=[
            *data.data_transforms.inputs,
            transforms.Normalize(stats, use_quantiles=data.use_quantile_norm),
            *data.model_transforms.inputs,
        ],
        output_transforms=[
            *data.model_transforms.outputs,
            transforms.Unnormalize(stats, use_quantiles=data.use_quantile_norm),
            *data.data_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
    )


def sample_requests():
    """Real requests recorded from our cube-and-bin simulation (scripts/make_server_samples.py)."""
    d = np.load(SAMPLES)
    return [
        {"observation/image": f, "observation/wrist_image": w, "observation/state": s, "prompt": str(d["prompt"])}
        for f, w, s in zip(d["front"], d["wrist"], d["state"])
    ]


def check_reply(reply):
    actions = np.asarray(reply["actions"])
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise RuntimeError(f"unexpected actions: shape {actions.shape}, all finite: {np.isfinite(actions).all()}")
    return actions
