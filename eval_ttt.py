import torch
from tictactoe import TicTacToe
from alpha_mcts import AMCTS
from model import ResNet
from trainer import SelfPlayTrainer
import random
import numpy as np

def ttt():
    game = TicTacToe()
    ckpt = torch.load("ckpt_TTT/model_iter_19.pt",map_location="cpu",weights_only=True)
    model = ResNet(game, num_res_blocks=2, C=64)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    b0 = np.array([[1,1,0],
                   [-1,0,0],
                   [0,-1,0]])    #immediate win-in-1
    b1 = np.array([[1,1,0],
                   [-1,-1,1],
                   [0,0,-1]])    #immediate win-in-1
    b2 = np.array([[-1,-1,0],
                   [1,0,0],
                   [1,0,0]])    #immediate must-block
    b3 = np.array([[-1,0,-1],
                   [0,1,0],
                   [1,0,-1]])   #forced loss
    b4 = np.array([[0,0,0],
                   [0,0,0],
                   [0,0,0]])    #empty opening board
    states = [b0,b1,b2,b3,b4]
    with torch.no_grad():
        for state in states:
            encoded_state = torch.tensor(game.get_encoded_state(state), dtype = torch.float32).unsqueeze(0)
            logits, value = model(encoded_state)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            print("Value:",value)
            for i in range(0,3):
                for _ in range(1):
                    print(probs[0,3*i], probs[0,3*i+1],probs[0,3*i+2])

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
       
if __name__ == "__main__":
    ttt()
