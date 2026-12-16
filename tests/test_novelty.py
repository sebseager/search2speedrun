"""Visit-count exploration bonus (env.py `novelty_coef`)."""
from sml.rl.env import ACTIONS, SmlEnv

from conftest import requires_rom

pytestmark = requires_rom  # every test here runs the emulator

RIGHT = next(i for i, m in enumerate(ACTIONS) if m == 0x10)


def run(env, n):
    env.reset(pre_n=0)
    out = []
    for _ in range(n):
        _, r, done, info = env.step(RIGHT)
        out.append(r)
        assert not done  # the test compares rewards without an end-of-episode term
    return out


def test_bonus_pays_new_cells_and_decays_with_episode_count():
    plain, nov = SmlEnv(), SmlEnv(novelty_coef=1.0)
    a, b1 = run(plain, 15), run(nov, 15)
    cells = len(nov._cells)
    assert cells > 3 and set(nov._cell_n.values()) == {1}
    assert abs(sum(b1) - sum(a) - cells) < 1e-9  # first episode: 1 per cell entered
    b2 = run(nov, 15)  # the same cells a second time: 1 / sqrt(2) each
    assert abs(sum(b2) - sum(a) - cells / 2 ** 0.5) < 1e-9
    assert all(x >= y - 1e-12 for x, y in zip(b2, a))  # never below the plain reward


def test_off_by_default():
    env = SmlEnv()
    run(env, 20)
    assert not env._cell_n and not env._cells
