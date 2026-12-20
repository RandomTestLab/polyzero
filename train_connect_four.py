import torch
from connect_four import ConnectFour
from alpha_mcts import AMCTS
from model import ResNet
from trainer import SelfPlayTrainer
import random
import numpy as np

def train():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    game = ConnectFour()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(game, num_res_blocks=4, C=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)  
    args = {
        "checkpoint_dir": "/kaggle/working/ckpt_c4",
        "games_per_iter": 128,
        "num_iterations": 120,
        "temp_threshold": 12,
        "temperature": 1.0,
        "buffer_size": 150000,
        "batch_size": 128,
        "epochs_per_iter": 1,
        "alpha": 0.7,
        "dirichlet_epsilon": 0.25,
        "c_puct": 1.5,
        "num_searches": 200,
        "num_parallel_games": 128,
        "augment_symmetry": True,
    }
    mcts = AMCTS(game, args=args, model=model) 
    trainer = SelfPlayTrainer(game, model, optimizer, mcts , args)

    trainer.learn(resume_path="/kaggle/input/notebooks/rj54321/notebook9d35695c44/ckpt_c4/model_iter_57.pt", load_buffer=True)
if __name__ == "__main__":
    train()