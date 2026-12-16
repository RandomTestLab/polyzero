import numpy as np
import pytest
from connect_four import ConnectFour


@pytest.fixture
def game():
    return ConnectFour()

def test_perspective(game):
    state = game.get_initial_state()
    assert(np.shape(state)==(6,7))

    state=np.array([[0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0],
                    [0,0,1,-1,1,0,0]])
    a2=np.array([[0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0],
                    [0,0,-1,1,-1,0,0]])
    a3=np.copy(state)

    assert(np.array_equal(game.flip_perspective(state), a2))    #checking flip
    assert(np.array_equal(state, a3)) #checking that a3 is not mutated
    assert(np.array_equal(game.flip_perspective(game.flip_perspective(state)), state))  #checking double flip

    encd = game.get_encoded_state(state)
    encd_flip=game.get_encoded_state(game.flip_perspective(state))
    
    assert encd.shape == (3, 6, 7)
    assert(np.array_equal(encd[0], encd_flip[2])) #plane 0 = -1 * plane 2
    assert(np.array_equal(encd[1], encd_flip[1])) #0 should not be changed

def test_wins(game):
    state=np.array([[0,0,0,0,0,0,0],
                    [0,0,1,0,0,0,0],
                    [0,0,1,0,0,0,0],
                    [0,0,1,0,0,0,0],
                    [0,0,-1,0,0,0,0],
                    [0,0,1,-1,1,0,0]])
    b1=   np.array([[1,1,1,1,0,0,0],
                    [0,0,1,0,0,0,0],
                    [0,0,1,0,0,0,0],
                    [0,0,1,0,0,0,0],
                    [0,0,-1,0,0,0,0],
                    [0,0,1,-1,1,0,0]])  #2
    b2=   np.array([[0,0,0,1,0,0,0],
                    [0,0,1,0,0,0,0],
                    [0,1,1,0,0,0,0],
                    [1,0,1,0,0,0,0],
                    [0,0,-1,0,0,0,0],
                    [0,0,1,-1,1,0,0]])#2
    b3=   np.array([[0,0,0,0,0,0,0],
                    [0,0,1,0,0,0,0],
                    [0,0,1,1,0,0,0],
                    [0,0,1,0,1,0,0],
                    [0,0,-1,0,0,1,0],
                    [0,0,1,-1,1,0,1]])#6
    b4=   np.array([[0,1,0,0,0,0,0],
                    [0,0,1,0,0,0,0],
                    [0,0,1,1,0,0,0],
                    [0,0,1,0,1,0,0],
                    [0,0,-1,0,0,1,0],
                    [0,0,1,-1,1,0,1]])#6
    next_state = game.get_next_state(state, 2)
    assert(game.get_valid_moves(next_state)[2] == 0)
    assert(game.check_win(next_state,2))
    assert(game.get_value_and_terminated(next_state, 2) == (1, True))
    assert(game.get_value_and_terminated(b1, 2) == (1, True))
    assert(game.get_value_and_terminated(b2, 2) == (1, True))
    assert(game.get_value_and_terminated(b3, 6) == (1, True))
    assert(game.get_value_and_terminated(b4, 6) == (1, True))
    assert(game.check_win(game.get_initial_state(), None) is False)
    assert(game.check_win(game.get_initial_state(), 0) is False)

def test_draws(game):
    state = np.array([
    [ 1, -1,  1, -1,  1, -1,  1],
    [ 1, -1,  1, -1,  1, -1,  1],
    [-1,  1, -1,  1, -1,  1, -1],
    [-1,  1, -1,  1, -1,  1, -1],
    [ 1, -1,  1, -1,  1, -1,  1],
    [-1,  1, -1,  1, -1,  1, -1],
                                ], dtype=np.int8)
    assert(np.sum(game.get_valid_moves(state)) ==0)
    assert(game.check_win(state, 6) is False)
    assert(game.get_value_and_terminated(state, 6) == (0, True))

def test_symmetry(game):

    state=np.array([[0,0,0,0,0,1,0],
                    [0,0,0,0,0,1,0],
                    [0,0,0,0, 1, 1,0],
                    [0,0,0, 0, 1,-1,0],
                    [0,0,0, -1,1,-1,0],
                    [0,0,-1,-1,1,-1,0]])
    pi = np.array([0,0,0.5,0.5,0,0,0])
    mov1 = game.get_valid_moves(state)
    state2, pi2 = game.get_symmetries(state, pi)
    mov2 = game.get_valid_moves(state2)

    assert state2.flags["C_CONTIGUOUS"]
    assert pi2.flags["C_CONTIGUOUS"]
    assert all(s>0 for s in state2.strides)
    assert all(s>0 for s in pi2.strides)
    for _ in range(7): 
        assert mov1[_] == mov2[6-_]
        assert pi[_] == pi2[6-_]
    assert game.check_win(state, 4) == game.check_win(state2, 2)