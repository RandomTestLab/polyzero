import torch
from tictactoe import TicTacToe
from alpha_mcts import AMCTS
from model import ResNet
from trainer import SelfPlayTrainer
import random
import numpy as np

def train():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    game = TicTacToe()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(game, num_res_blocks=2, C=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)  
    args = {
        "checkpoint_dir": "ckpt_TTT",
        "games_per_iter": 60,
        "num_iterations": 20,
        "temp_threshold": 2,
        "temperature": 1.0,
        "buffer_size": 3000,
        "batch_size": 64,
        "epochs_per_iter": 4,
        "alpha": 1.0,
        "dirichlet_epsilon": 0.25,
        "c_puct": 1.5,
        "num_searches": 60
    }
    mcts = AMCTS(game, args=args, model=model) 
    trainer = SelfPlayTrainer(game, model, optimizer, mcts , args)

    trainer.learn()
if __name__ == "__main__":
    train()