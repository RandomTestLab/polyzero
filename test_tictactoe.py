import numpy as np
import pytest
from tictactoe import TicTacToe


@pytest.fixture
def game():
    return TicTacToe()

def test_perspective(game):
    state = game.get_initial_state()
    assert(np.shape(state)==(3,3))

    state=np.array([[1,0,1],
                    [-1,0,-1],
                    [0,0,0]])
    a2=np.array([[-1,0,-1],
                    [1,0,1],
                    [0,0,0]])
    a3=np.copy(state)

    assert(np.array_equal(game.flip_perspective(state), a2))    #checking flip
    assert(np.array_equal(state, a3)) #checking that a3 is not mutated
    assert(np.array_equal(game.flip_perspective(game.flip_perspective(state)), state))  #checking double flip

    encd=game.get_encoded_state(state)
    encd_flip=game.get_encoded_state(game.flip_perspective(state))
    
    assert(np.array_equal(encd[0], encd_flip[2])) #plane 0 = -1 * plane 2
    assert(np.array_equal(encd[1], encd_flip[1])) #0 should not be changed

def test_wins(game):
    state = game.get_initial_state()
    state=np.array([[-1,1,-1],
                    [1,1,-1],
                    [-1,1,1]])
    next_state = game.get_next_state(state, 1)
    assert(np.sum(game.get_valid_moves(next_state)) == 0)
    assert(game.check_win(next_state,1))
    assert(game.get_value_and_terminated(next_state, 1) == (1, True))
    assert(game.check_win(game.get_initial_state(), None) is False)
    assert(game.check_win(game.get_initial_state(), 0) is False)

def test_draws(game):
    state=np.array([[1,-1,1],
                    [-1,-1,1],
                    [1,1,-1]])
    assert(np.sum(game.get_valid_moves(state)) ==0)
    assert(game.check_win(state, 8) is False)
    assert(game.get_value_and_terminated(state, 8) == (0, True))