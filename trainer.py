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
from self_play_pool import SelfPlayPool
class SPG:
    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []
        self.root = None
        self.node = None


class SelfPlayTrainer:
    def __init__(self, game, model, optimizer, mcts, args, scheduler=None):
        self.game = game
        self.model = model
        self.optimizer = optimizer
        self.mcts = mcts
        self.args = args
        self.scheduler = scheduler
        self.memory =  collections.deque(maxlen = self.args["buffer_size"])
        self.model_cfg = self.args["model_cfg"]

        self.start_iteration = 0
        self.checkpoint_dir = self.args["checkpoint_dir"]
        self.games_per_iter = self.args["games_per_iter"]
        self.num_parallel_games = self.args["num_parallel_games"]
        self.num_iterations = self.args["num_iterations"]
        self.augment_symmetry = self.args["augment_symmetry"]
        
        self.temp_threshold = self.args["temp_threshold"]
        self.temperature = self.args["temperature"]
        
        self.buffer_size = self.args["buffer_size"]
        self.batch_size = self.args["batch_size"]
        self.epochs_per_iter = self.args["epochs_per_iter"]

        self.scheduler = MultiStepLR(
            self.optimizer,
            milestones=self.args.get("lr_milestones", [60,95]),
            gamma=self.args.get("lr_gamma", 0.3)
        )
        

    @property
    def device(self) -> torch.device:
        first_param = next(self.model.parameters(), None)
        return first_param.device if first_param is not None else torch.device("cpu")
    
    @torch.no_grad()
    def self_play(self, num_games: int) -> list[tuple]:
        self.model.eval()
        active_spgs = [SPG(self.game) for _ in range(num_games)]
        batch_outcomes = {1: 0, 0:0, -1: 0}
        batch_plies = 0
        is_terminal = False
        player = 1
        ply = 0
        return_memory = []   #check type of dict

        while active_spgs:
            policies = self.mcts.search_batch(active_spgs, True)

            for i in range(len(active_spgs)-1, -1, -1):
                spg = active_spgs[i]
                pi = policies[i]

                spg.memory.append((self.game.get_encoded_state(spg.state), pi, player))

                #Apply temperature (based on ply) and sampe a python int action
                if ply < self.args["temp_threshold"] and self.args["temperature"] > 0:
                    scaled = np.asarray(pi, dtype=float) ** (1.0 / self.args["temperature"])
                    action = int(np.random.choice(self.game.action_size, p= scaled / np.sum(scaled)))    #probability of impossible moves is 0 so they get ignored
                else:
                    action = int(np.argmax(pi))

                spg.state = self.game.get_next_state(spg.state, action)

                value, is_terminal = self.game.get_value_and_terminated(spg.state, action)

                if is_terminal:
                    p1_outcome = int(value if player == 1 else -value)
                    batch_outcomes[p1_outcome] += 1
                    batch_plies += len(spg.memory)
                    for hist_state, hist_pi, hist_player in spg.memory:
                        outcome = value if hist_player == player else -value
                        return_memory.append((hist_state, hist_pi, outcome))
                        if self.augment_symmetry:
                            return_memory.append((hist_state[..., ::-1].copy(), hist_pi[::-1].copy(), outcome))   #Connect-4 is LR symmetric
                    active_spgs.pop(i)
                else:
                    spg.state = self.game.flip_perspective(spg.state)

            player *= -1
            ply += 1

        return return_memory, batch_outcomes, batch_plies  

    """     @torch.no_grad()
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

        return game_memory """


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

    def learn(self):
        use_cuda = next(self.model.parameters()).device.type == "cuda"
        base_seed = self.args.get("seed", 0)
        with SelfPlayPool(
            use_cuda=use_cuda,
            game_cls=type(self.game),
            model_cfg=self.model_cfg,
            args=self.args,
            num_workers=self.args.get("num_workers", 4),
        ) as pool:
            for iteration in range(self.start_iteration, self.num_iterations):  
                t0 = time.perf_counter()
                examples, outcomes, plies = pool.collect(iteration, self.model, self.games_per_iter, base_seed)
                self.memory.extend(examples)

                self_play_time = time.perf_counter() - t0
                
                if len(self.memory) < 2: continue
                t1 = time.perf_counter()

                policy_loss, value_loss = self.train(self.memory)

                train_time = time.perf_counter() -t1
                current_lr = self.optimizer.param_groups[0]["lr"]
                if self.scheduler is not None:
                    self.scheduler.step()

                print(f"iter:{iteration} buf:{len(self.memory)} W/D/L:{outcomes[1]}/{outcomes[0]}/{outcomes[-1]} plies:{plies/self.games_per_iter :.1f} lr:{current_lr:.1e} p_loss:{policy_loss:.4f} v_loss:{value_loss:.4f} sp:{self_play_time:.2f}s tr:{train_time:.2f}s")

                self.save_checkpoint(iteration, save_buffer=True)

    def _save_buffer(self, path: str | Path):
        if len(self.memory) == 0:
            return

        
        states, pis, zs = zip(*self.memory)
        states_arr = np.stack(states).astype(np.float32)
        policies_arr = np.stack(pis).astype(np.float32)
        values_arr = np.stack(zs).astype(np.float32)

        tmp_path = f"{path}.tmp"
        with open(tmp_path, "wb") as f:
            np.savez(f, states=states_arr, policies=policies_arr, values=values_arr)
        os.replace(tmp_path, path)

    def _load_buffer(self, path: str | Path):
        maxlen = self.args["buffer_size"]
        with np.load(path) as data:
            states = data["states"]
            policies = data["policies"]
            values = data["values"]
        if not (len(states) == len(policies) == len(values)):
            raise ValueError(
                f"Mismatched buffer array lengths in {path}: "
                f"{len(states)}, {len(policies)}, {len(values)}"
            )
        start = max(0, len(states) - maxlen)
        states = states[start:].astype(np.float32, copy=False)
        policies = policies[start:].astype(np.float32, copy=False)
        values = values[start:]

        self.memory = collections.deque(
            (
                (s.copy(), p.copy(), float(v))
                for s, p, v in zip(states, policies, values)
            ),maxlen=maxlen

        )
    def load_checkpoint(self, path, load_optimizer=None, load_scheduler=None, load_buffer=True, buffer_path=None):
        checkpoint = torch.load(path, map_location = self.device, weights_only = True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if load_optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if load_scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if load_buffer:
            if buffer_path is not None:
                resolved_path = Path(buffer_path)
                if not resolved_path.is_file():
                    raise FileNotFoundError(f"Replay buffer not found: {resolved_path}")
                self._load_buffer(resolved_path)
            else:
                resolved_path = Path(path).parent / "latest_buffer.npz"
                if resolved_path.is_file():
                    self._load_buffer(resolved_path)
                else:
                    self.memory.clear()
                    print(
                        f"Warning: default replay buffer not found at {resolved_path}; "
                        "continuing with an empty memory."
                    )

        self.start_iteration = checkpoint["iteration"] + 1

    def save_checkpoint(self, iteration: int, save_buffer=True):
        os.makedirs(self.checkpoint_dir, exist_ok = True)
        
        final_path = os.path.join(self.checkpoint_dir, f"model_iter_{iteration}.pt")
        tmp_path = final_path + ".tmp"
        safe_args = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in self.args.items()
        }
        torch.save({"iteration": int(iteration),
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "args": safe_args,
                    "scheduler_state_dict": self.scheduler.state_dict(),}, tmp_path)
        os.replace(tmp_path, final_path)
        if save_buffer:
            buffer_path = os.path.join(self.checkpoint_dir, "latest_buffer.npz")
            self._save_buffer(buffer_path)
        return final_path