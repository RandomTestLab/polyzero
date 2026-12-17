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

class SelfPlayTrainer:
    def __init__(self, game, model, optimizer, mcts, args):
        self.game = game
        self.model =model
        self.optimizer = optimizer
        self.mcts = mcts
        self.args = args
        self.memory =  collections.deque(maxlen = self.args["buffer_size"])
        
        self.checkpoint_dir = self.args["checkpoint_dir"]
        self.games_per_iter = self.args["games_per_iter"]
        self.num_iterations = self.args["num_iterations"]

        self.temp_threshold = self.args["temp_threshold"]
        self.temperature = self.args["temperature"]
        
        self.buffer_size = self.args["buffer_size"]
        self.batch_size = self.args["batch_size"]
        self.epochs_per_iter = self.args["epochs_per_iter"]

    @property
    def device(self) -> torch.device:
        first_param = next(self.model.parameters(), None)
        return first_param.device if first_param is not None else torch.device("cpu")
    
    @torch.no_grad()
    def self_play(self):
        self.model.eval()

        state = self.game.get_initial_state()
        is_terminal = False
        player = 1
        ply = 0
        game_memory = []   #check type of dict
        
        while not is_terminal:
            action_probs = self.mcts.search(state, True)
            
            game_memory.append((self.game.get_encoded_state(state), action_probs, player))

            if ply < self.args["temp_threshold"] and self.args["temperature"] > 0:
                scaled = np.asarray(action_probs, dtype=float) ** (1.0 / self.args["temperature"])
                action = int(np.random.choice(self.game.action_size, p= scaled / np.sum(scaled)))    #probability of impossible moves is 0 so they get ignored
            else:
                action = np.argmax(action_probs)

            state = self.game.get_next_state(state, action)
            ply+=1
            value, is_terminal = self.game.get_value_and_terminated(state, action)
            if is_terminal:
                break

            state = self.game.flip_perspective(state)
            player *= -1

        for i in range(len(game_memory)):
            if game_memory[i][2] == player:
                game_memory[i] = (game_memory[i][0], game_memory[i][1], +value)
            else:
                game_memory[i] = (game_memory[i][0], game_memory[i][1], -value)

        return game_memory


    def train(self, memory):
        self.model.train()

        if len(memory) < 2:
            return (0.0, 0.0)
        total_policy_loss=total_value_loss=num_batches =0.0

        for _ in range(self.epochs_per_iter):
            samples = list(memory)
            random.shuffle(samples)
            device = self.device
            for start in range(0, len(samples), self.args["batch_size"]):
                batch = samples[start : start + self.args["batch_size"]]        #creating mini batches
                if len(batch) < 2:  #if B==1, then variance isn't possible
                    continue

                states, pis, zs = zip(*batch)
                states_t = torch.from_numpy(np.array(states, dtype = np.float32)).to(device )
                policy_targets_t = torch.from_numpy(np.array(pis, dtype = np.float32)).to(device)
                value_targets_t = torch.from_numpy(np.array(zs, dtype = np.float32)).to(device).view(-1,1) #changes the dimension if needed, -1 means autocalculate aka (B,1)

                policy_logits, value_pred = self.model(states_t)
                policy_loss = F.cross_entropy(policy_logits, policy_targets_t)
                value_loss = F.mse_loss(value_pred, value_targets_t)
                
                loss = policy_loss + value_loss

                self.optimizer.zero_grad()  #wipes old grad values, keeps computation values intact
                loss.backward()
                #   torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                total_policy_loss +=policy_loss.item()
                total_value_loss +=value_loss.item()
                num_batches+=1
        return total_policy_loss / num_batches, total_value_loss / num_batches

    def learn(self, resume_path: str | None = None):
        start_iteration = 0
        if resume_path is not None:
            start_iteration = self.load_checkpoint(resume_path)

        for iteration in range(start_iteration, self.num_iterations):  
            self.model.eval()

            outcomes = {1: 0, 0: 0, -1: 0}
            plies = 0
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(self.games_per_iter):
                    game_examples = self.self_play()
                    self.memory.extend(game_examples)
                    outcomes[game_examples[0][2]] +=1 # 1 line tally of game outcomes
                    plies += len(game_examples)
                self_play_time = time.perf_counter() - t0
            if len(self.memory) < 2: continue
            t1 = time.perf_counter()

            policy_loss, value_loss = self.train(self.memory)

            train_time = time.perf_counter() -t1

            print(f"iter:{iteration} buf:{len(self.memory)} W/D/L:{outcomes[1]}/{outcomes[0]}/{outcomes[-1]} plies:{plies/self.games_per_iter :.1f} p_loss:{policy_loss:.4f} v_loss:{value_loss:.4f} sp:{self_play_time:.2f}s tr:{train_time:.2f}s")

            self.save_checkpoint(iteration)



    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location = self.device, weights_only = True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        return checkpoint["iteration"] + 1

    def save_checkpoint(self, iteration: int):
        os.makedirs(self.checkpoint_dir, exist_ok = True)
        
        final_path = os.path.join(self.checkpoint_dir, f"model_iter_{iteration}.pt")
        tmp_path = final_path + ".tmp"
        torch.save({"iteration": int(iteration),
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "args": self.args}, tmp_path)
        os.replace(tmp_path, final_path)
        return final_path