import numpy as np
import pytest
from tictactoe import TicTacToe
from mcts import MCTS


args = {"C": 2.0 , "num_searches":500}

@pytest.fixture
def game():
    return TicTacToe()


def test_board_setup(game):
    mc = MCTS(game, args)
    a = np.array([[0, 0, 0],
               [0, 0, 0],
               [0, 0, 0]])
    assert np.isclose(np.sum(mc.search(a)), 1.0)

    a = np.array([[1, 0, 0],
               [-1, -1, 0],
               [0, 1, 0]])
    assert np.argmax(mc.search(a)) == 5

    a = np.array([[1, 1, -1],
               [-1, -1, 1],
               [-1, 1, 0]])
    assert mc.search(a)[8] == 1.0