import torch
import torch.nn as nn
import torch.nn.functional as F
from tictactoe import TicTacToe
import numpy as np
from alpha_mcts import AMCTS
from model import ResNet
import collections
import random
import os
import time
from pathlib import Path
from torch.optim.lr_scheduler import MultiStepLR

class SPG:
    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []
        self.root = None
        self.node = None

@torch.no_grad()
def self_play(game, mcts, args, num_games: int) -> list[tuple]:
    active_spgs = [SPG(game) for _ in range(num_games)]
    batch_outcomes = {1: 0, 0:0, -1: 0}
    batch_plies = 0
    is_terminal = False
    player = 1
    ply = 0
    return_memory = []   #check type of dict

    while active_spgs:
        policies = mcts.search_batch(active_spgs, True)

        for i in range(len(active_spgs)-1, -1, -1):
            spg = active_spgs[i]
            pi = policies[i]

            spg.memory.append((game.get_encoded_state(spg.state), pi, player))

            #Apply temperature (based on ply) and sampe a python int action
            if ply < args["temp_threshold"] and args["temperature"] > 0:
                scaled = np.asarray(pi, dtype=float) ** (1.0 / args["temperature"])
                action = int(np.random.choice(game.action_size, p= scaled / np.sum(scaled)))    #probability of impossible moves is 0 so they get ignored
            else:
                action = int(np.argmax(pi))

            spg.state = game.get_next_state(spg.state, action)

            value, is_terminal = game.get_value_and_terminated(spg.state, action)

            if is_terminal:
                p1_outcome = int(value if player == 1 else -value)
                batch_outcomes[p1_outcome] += 1
                batch_plies += len(spg.memory)
                for hist_state, hist_pi, hist_player in spg.memory:
                    outcome = value if hist_player == player else -value
                    return_memory.append((hist_state, hist_pi, outcome))
                    if args["augment_symmetry"]:
                        return_memory.append((hist_state[..., ::-1].copy(), hist_pi[::-1].copy(), outcome))   #Connect-4 is LR symmetric
                active_spgs.pop(i)
            else:
                spg.state = game.flip_perspective(spg.state)

        player *= -1
        ply += 1

    return return_memory, batch_outcomes, batch_plies  
