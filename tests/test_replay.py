import numpy as np

from rlc4aircraft.agents.replay_buffer import ReplayBuffer
from rlc4aircraft.contracts import map_action_norm_to_physical, map_action_physical_to_norm


def test_replay_capacity_eviction():
    buf = ReplayBuffer(10, 3, 2)
    obs = np.zeros(3)
    for ep in range(25):
        buf.push(obs + ep, np.zeros(2), ep, obs + ep + 1, ep % 2, ep)
    assert len(buf) == 10
    batch = buf.sample(10, np.random.default_rng(0))
    np.testing.assert_array_equal(np.sort(batch.episode_id), np.arange(15, 25))
    np.testing.assert_array_equal(batch.obs[:, 0], batch.episode_id)
    np.testing.assert_array_equal(batch.next_obs[:, 0], batch.episode_id + 1)
    np.testing.assert_array_equal(batch.reward, batch.episode_id)
    np.testing.assert_array_equal(batch.terminated, batch.episode_id % 2)


def test_replay_store_norm_action():
    buf = ReplayBuffer(50, 3, 4)
    rng = np.random.default_rng(0)
    actions = rng.uniform(-0.9, 0.9, (50, 4))
    actions[:, 3] = rng.uniform(0.02, 0.98, 50)
    for ep, physical in enumerate(actions):
        buf.push(np.zeros(3), map_action_physical_to_norm(physical), 0, np.ones(3), False, ep)
    batch = buf.sample(50, rng)
    actual = [map_action_norm_to_physical(action) for action in batch.action_norm]
    np.testing.assert_allclose(actual, actions[batch.episode_id], rtol=1e-6, atol=0)
