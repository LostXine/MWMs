import torch

from mwm.models.scheduler import FlowMatchScheduler


def test_training_grid_and_weights():
    s = FlowMatchScheduler(shift=5.0, sigma_min=0.0)
    s.set_timesteps(1000, training=True)
    assert len(s.timesteps) == 1000
    assert s.timesteps[0] == 1000.0 and s.timesteps[-1] > 0  # extra_one_step drops sigma_min
    assert torch.all(s.timesteps[:-1] > s.timesteps[1:])
    torch.testing.assert_close(s.linear_timesteps_weights.sum(), torch.tensor(1000.0))


def test_bf16_timestep_lookup_matches_old_behaviour():
    s = FlowMatchScheduler()
    s.set_timesteps(1000, training=True)
    ids = torch.arange(1000)
    looked_up = torch.stack([s.index(s.timesteps[i].to(torch.bfloat16)) for i in ids])
    # bf16 keeps ~7 mantissa bits, so near t=1000 many grid points round onto one: ids 0..9 all map to 0.
    assert looked_up[:10].tolist() == [0] * 10
    assert (looked_up != ids).sum() == 706 and (looked_up - ids).abs().max() == 10
    assert torch.equal(torch.stack([s.index(t) for t in s.timesteps]), ids)  # float32 lookups are exact


def test_sampling_reaches_clean_sample():
    s = FlowMatchScheduler()
    s.set_timesteps(4, shift=5.0)
    x0, noise = torch.randn(2, 3), torch.randn(2, 3)
    x = noise.clone()
    for t in s.timesteps:  # exact flow for a straight path: v = noise - x0
        x = s.step(noise - x0, t, x)
    torch.testing.assert_close(x, x0)
    torch.testing.assert_close(s.add_noise(x0, noise, s.timesteps[0]), noise)
