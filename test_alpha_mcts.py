import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
from types import SimpleNamespace
from tictactoe import TicTacToe
import numpy as np
from alpha_mcts import AMCTS
from model import ResNet
from trainer import SPG
from connect_four import ConnectFour
args = {"c_puct": 2.0 , "num_searches":150, "alpha" : 0.8, "dirichlet_epsilon" : 0.25}

@pytest.fixture
def game():
    return TicTacToe()


class DUMMY_MODEL(nn.Module):
    def __init__(self, game, num_res_blocks ,C):
        super().__init__()
        self.game = game
        self.action_size = self.game.action_size
    def forward(self, x):
        return torch.tensor(np.zeros((x.shape[0], self.action_size)), dtype= torch.float32), torch.zeros((x.shape[0],1), dtype = torch.float32)
class BIAS_DUMMY_MODEL(nn.Module):
    def __init__(self, game, num_res_blocks ,C):
        super().__init__()
        self.game = game
        self.action_size = self.game.action_size
        self.target = torch.tensor(self.game.get_encoded_state(np.array([[0,-1,0],
                                                                    [0,0,0],
                                                                    [0,0,0]])), dtype = torch.float32).unsqueeze(0)
    def forward(self, x):
        policy=torch.zeros((1, self.action_size), dtype=torch.float32)


        value =torch.tensor([[0.0]], dtype = torch.float32)

        if torch.equal(self.target,x):
            value[0,0] = -1.0
        return policy, value
class ADV_DUMMY_MODEL(nn.Module):
    def __init__(self, game, num_res_blocks ,C):
        super().__init__()
        self.game = game
        self.action_size = self.game.action_size
    def forward(self, x):
        policy = torch.zeros((1, self.action_size), dtype=torch.float32)
        policy = policy.masked_fill(torch.as_tensor([1,0,0,0,0,0,0,0,0], dtype = torch.bool), +100.0)
        return policy, torch.tensor([[0.0]], dtype = torch.float32)


def test_dum_AMCTS(game):
    b1 = np.array([[1,1,0],
                   [-1,-1,0],
                   [0,0,0]
    ])
    b2 = np.array([[1,0,0],
                   [-1,-1,0],
                   [0,0,0]
    ])

    a_mc= AMCTS(game, args, DUMMY_MODEL(game, 4, 64) )
    assert np.argmax(a_mc.search(b1, False)) == 2
    assert np.argmax(a_mc.search(b2, False)) == 5
def test_bias_dum_AMCTS(game):
    b1 = np.array([[0,0,0],
                   [0,0,0],
                   [0,0,0]
    ])
    a_mc= AMCTS(game, {"c_puct": 2.0 , "num_searches":40, "alpha" : 0.8, "dirichlet_epsilon" : 0.25}, BIAS_DUMMY_MODEL(game, 4, 64) )
    assert np.argmax(a_mc.search(b1, False)) == 1

def test_adv_AMCTS(game):
    b1 = np.array([[1,0,0],
                   [0,0,0],
                   [0,0,0]
    ])

    a_mc= AMCTS(game, args, ADV_DUMMY_MODEL(game, 4, 64) )
    probs = a_mc.search(b1, False)
    assert np.isclose(np.sum(probs), 1.0)
    assert probs[0]==0.0
    assert not np.isnan(probs).any()

def test_resnet(game):
    b1 = np.array([[1,1,-1],
                   [0,0,-1],
                   [0,0,0]
        ])
    
    a_mc= AMCTS(game, args, ResNet(game, 2, 32) )
    probs = a_mc.search(b1, False)
    assert np.shape(probs) == (game.action_size,)
    assert not np.any(probs < 0)

    assert np.isclose(np.sum(probs), 1.0)
    assert np.array_equal(probs[[0, 1, 2, 5]],np.array([0.0, 0.0, 0.0, 0.0]))
    assert not np.isnan(probs).any()

def test_batching(game):
    b1 = np.array([[1,1,0],
                   [-1,-1,0],
                   [0,0,0]
    ])
    b2 = np.array([[1,0,0],
                   [-1,-1,0],
                   [0,0,0]
    ])

    a_mc= AMCTS(game, args, DUMMY_MODEL(game, 4, 64) )
    spg1 =SPG(game)
    spg2 =SPG(game)
    spg1.state = b1
    spg2.state = b2
    s1, s2=a_mc.search_batch([spg1,spg2], False)

    assert np.allclose(a_mc.search(b1, False),s1)
    assert np.allclose(a_mc.search(b2, False),s2)
    assert np.argmax(s1) == 2

def test_illegal_masking_and_empty_queue_guard():
    game = ConnectFour()
    # 1. Board with 5 full columns (cols 0-4 full, cols 5-6 open)
    #    Piece count: 15 (1), 15 (-1) | Non-terminal | Legal moves: [5, 6]
    board_5_full_cols = np.array([
        [ 1, -1,  1, -1,  1,  0,  0],
        [ 1, -1,  1, -1,  1,  0,  0],
        [-1,  1, -1,  1, -1,  0,  0],
        [-1,  1, -1,  1, -1,  0,  0],
        [ 1, -1,  1, -1,  1,  0,  0],
        [-1,  1, -1,  1, -1,  0,  0],
    ])

    # 2. Board 1 ply from terminal (cols 0-5 full, only cell (0, 6) open)
    #    Piece count: 20 (1), 21 (-1) | Non-terminal | Legal move: [6] -> terminal draw
    board_1_ply_to_terminal = np.array([
        [ 1, -1,  1, -1,  1, -1,  0],
        [ 1, -1,  1, -1,  1, -1,  1],
        [-1,  1, -1,  1, -1,  1, -1],
        [-1,  1, -1,  1, -1,  1, -1],
        [ 1, -1,  1, -1,  1, -1,  1],
        [-1,  1, -1,  1, -1,  1, -1],
    ])
    a_mc= AMCTS(game, args, DUMMY_MODEL(game, 4, 64) )
    spg1 =SPG(game)
    spg2 =SPG(game)
    spg1.state = board_5_full_cols
    spg2.state = board_1_ply_to_terminal
    s1, s2=a_mc.search_batch([spg1,spg2], False)
    for i in range(0,5):
        assert s1[i] == 0  
    assert s2[6] == 1.0 