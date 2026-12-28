import time
import numpy as np
import pytest
import torch

from connect_four import ConnectFour
from model import ResNet
from self_play_pool import SelfPlayPool

MODEL_CFG = {"num_res_blocks": 1, "C": 16}

# Match these keys to whatever your AMCTS and self_play expect
BASE_ARGS = {
        "checkpoint_dir": "/kaggle/working/ckpt_c4",
        "games_per_iter": 128,
        "num_iterations": 1,
        "temp_threshold": 12,
        "temperature": 1.0,
        "buffer_size": 150000,
        "batch_size": 128,
        "epochs_per_iter": 1,
        "alpha": 0.7,
        "dirichlet_epsilon": 0.25,
        "c_puct": 1.5,
        "num_searches": 10,
        "num_parallel_games": 32,
        "augment_symmetry": True,
    }


class _BadModel:
    """Triggers a real load_state_dict crash inside workers without monkeypatching."""
    def state_dict(self):
        return {"nonexistent_weight": torch.zeros(1)}


@pytest.fixture(scope="module")
def cpu_pool():
    with SelfPlayPool(
        use_cuda=False,
        game_cls=ConnectFour,
        model_cfg=MODEL_CFG,
        args=BASE_ARGS,
        num_workers=4,
    ) as pool:
        yield pool


def _fresh_model(seed: int = 0):
    torch.manual_seed(seed)
    model = ResNet(ConnectFour(), **MODEL_CFG)
    model.eval()
    return model


def test_split_accounting_and_shapes(cpu_pool):
    assert cpu_pool.worker_devices == {0: "cpu", 1: "cpu", 2: "cpu", 3: "cpu"}

    game = ConnectFour()
    init_enc = game.get_encoded_state(game.get_initial_state())
    model = _fresh_model(0)

    # 6 games -> uneven [2, 2, 1, 1]; 2 games -> idle workers [1, 1, 0, 0]
    for total_games in (6, 2):
        memory, outcomes, plies = cpu_pool.collect(0, model, total_games, base_seed=42)

        assert sum(outcomes.values()) == total_games
        assert plies >= total_games * 7  # min Connect-4 game length is 7 plies
        assert len(memory) in (plies, 2 * plies)  # handles optional horizontal symmetry

        for state, pi, z in memory[:10]:
            assert state.shape == init_enc.shape
            assert pi.shape == (game.action_size,)
            assert np.isclose(pi.sum(), 1.0, atol=1e-5)
            assert z in (-1.0, 0.0, 1.0)

    # 0 games -> clean empty return without hanging
    memory, outcomes, plies = cpu_pool.collect(0, model, total_games=0, base_seed=42)
    assert memory == []
    assert sum(outcomes.values()) == 0
    assert plies == 0


def test_determinism_and_rng_independence(cpu_pool):
    game = ConnectFour()
    init_enc = game.get_encoded_state(game.get_initial_state())
    model = _fresh_model(1)

    mem_a, out_a, plies_a = cpu_pool.collect(0, model, total_games=4, base_seed=42)
    mem_b, out_b, plies_b = cpu_pool.collect(0, model, total_games=4, base_seed=42)

    # Exact repeatability across identical (iteration, base_seed)
    assert out_a == out_b
    assert plies_a == plies_b
    assert len(mem_a) == len(mem_b)
    for (s1, p1, z1), (s2, p2, z2) in zip(mem_a, mem_b):
        assert np.array_equal(s1, s2)
        assert np.array_equal(p1, p2)
        assert z1 == z2

    # Different workers must not share the same RNG stream
    opening_pis = [pi for s, pi, _ in mem_a if np.array_equal(s, init_enc)]
    assert len(opening_pis) >= 4
    assert any(not np.allclose(opening_pis[0], p) for p in opening_pis[1:])

    # Next iteration must advance the seed
    mem_next, _, _ = cpu_pool.collect(1, model, total_games=4, base_seed=42)
    same_run = len(mem_a) == len(mem_next) and all(
        np.array_equal(a[1], b[1]) for a, b in zip(mem_a, mem_next)
    )
    assert not same_run


def test_weight_sync_updates_workers(cpu_pool):
    model = _fresh_model(2)
    mem_before, _, _ = cpu_pool.collect(0, model, total_games=4, base_seed=99)

    torch.manual_seed(12345)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 3.0)

    # Same iteration and seed: only synced weights can change outputs
    mem_after, _, _ = cpu_pool.collect(0, model, total_games=4, base_seed=99)
    identical = len(mem_before) == len(mem_after) and all(
        np.allclose(a[1], b[1]) for a, b in zip(mem_before, mem_after)
    )
    assert not identical


def test_clean_context_manager_shutdown():
    with SelfPlayPool(
        use_cuda=False,
        game_cls=ConnectFour,
        model_cfg=MODEL_CFG,
        args=BASE_ARGS,
        num_workers=4,
    ) as pool:
        pool.collect(0, _fresh_model(3), total_games=4, base_seed=7)

    assert all(not p.is_alive() for p in pool.workers)
    assert all(p.exitcode == 0 for p in pool.workers)  # polite stop, not SIGTERM/SIGKILL


def test_startup_crash_fails_fast():
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="failed during startup"):
        SelfPlayPool(
            use_cuda=False,
            game_cls=ConnectFour,
            model_cfg={"invalid_kwarg": 123},
            args=BASE_ARGS,
            num_workers=4,
            startup_timeout=30.0,
        )
    assert time.monotonic() - t0 < 15.0


def test_runtime_crash_fails_fast_and_cleans_up():
    pool = SelfPlayPool(
        use_cuda=False,
        game_cls=ConnectFour,
        model_cfg=MODEL_CFG,
        args=BASE_ARGS,
        num_workers=4,
    )
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="crashed"):
        pool.collect(0, _BadModel(), total_games=4, base_seed=42)

    assert time.monotonic() - t0 < 10.0
    assert all(not p.is_alive() for p in pool.workers)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_round_robin_smoke():
    num_gpus = torch.cuda.device_count()
    expected_devices = {f"cuda:{i % num_gpus}" for i in range(4)}

    with SelfPlayPool(
        use_cuda=True,
        game_cls=ConnectFour,
        model_cfg=MODEL_CFG,
        args=BASE_ARGS,
        num_workers=4,
    ) as pool:
        assert set(pool.worker_devices.values()) == expected_devices
        model = _fresh_model(4).to("cuda:0")
        memory, outcomes, plies = pool.collect(0, model, total_games=8, base_seed=42)
        assert sum(outcomes.values()) == 8
        assert len(memory) in (plies, 2 * plies)