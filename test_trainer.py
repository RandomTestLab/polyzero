import torch
import torch.nn as nn
import torch.nn.functional as F
from tictactoe import TicTacToe
import numpy as np
from alpha_mcts import AMCTS
from model import ResNet
import collections
import random
from trainer import SelfPlayTrainer
import pytest
import math

@pytest.fixture
def game():
    return TicTacToe


class ScriptedMCTS:
    def __init__(self, moves, on_search = None):
        self.moves = list(moves)
        self.on_search = on_search
        self.idx= 0
    def search(self, state, add_noise = True):
        if self.on_search is not None:
            self.on_search()
        move = self.moves[self.idx % len(self.moves)]
        self.idx+=1
        if isinstance(move, int):
            probs = np.zeros(9, dtype = np.float32)
            probs[move] = 1.0
            return probs
        return np.asarray(move, dtype = np.float32)

def make_trainer(tmp_path, mcts= ScriptedMCTS([0,3,1,4,2]), **arg_overrides):
    game = TicTacToe()
    model = ResNet(game, num_res_blocks =1 , C =16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    args = {
        "checkpoint_dir": str(tmp_path),
        "games_per_iter": 1,
        "num_iterations": 1,
        "temp_threshold": 0,
        "temperature": 1.0,
        "buffer_size": 100,
        "batch_size": 4,
        "epochs_per_iter": 1,
        **arg_overrides,
    }
    trainer = SelfPlayTrainer(game, model, optimizer, mcts , args)
    return trainer
@pytest.mark.parametrize("moves, expected_z",
    [
        ([0, 3, 1, 4, 2], [1.0, -1.0, 1.0, -1.0, 1.0]),
        ([0, 3, 1, 4, 8, 5], [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
        ([0, 1, 2, 4, 3, 5, 7, 6, 8], [0.0] * 9)
    ])  #checking value sign, and if temperature chooses greedily and doesn't overwrite pi_target
def test_iself_play_outcomes_perspective_and_soft_pi(tmp_path, moves, expected_z):
    soft_pi = np.array([0.7, 0.3, 0,0,0,0,0,0,0],dtype = np.float32)
    scripted = [soft_pi, *moves[1:]]
    trainer = make_trainer(tmp_path, mcts = ScriptedMCTS(scripted), temp_threshold=0)

    examples = trainer.self_play()
    # outcomes and length
    assert len(examples) == len(expected_z)
    assert [z for _,_,z in examples] == expected_z

    #encoded state shape and dtype
    for state, _,_ in examples:
        assert state.shape == (3,3,3)
        assert state.dtype == np.float32

    #canonical perspective check
    assert examples[1][0][0,0,0] == 0 #self plane
    assert examples[1][0][2,0,0] == 1 #opponent plane

    #soft target preserved
    np.allclose(examples[0][1], [0.7,0.3,0,0,0,0,0,0,0])

def test_train_exact_loss_and_edge_batches(tmp_path):
    trainer = make_trainer(tmp_path, batch_size =2,epochs_per_iter =1)
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=0.0, weight_decay=0.0)

    #exact loss
    s1 = trainer.game.get_encoded_state(trainer.game.get_initial_state())
    s2 = trainer.game.get_encoded_state(trainer.game.get_next_state(trainer.game.get_initial_state(), 0))
    pi1 = np.array([0.7,0.3,0,0,0,0,0,0,0])     
    pi2 = np.array([0,0.4,0.6,0,0,0,0,0,0])     
    buf = [(s1,pi1,1.0),(s2,pi2,-1.0)]

    p_loss ,v_loss = trainer.train(buf)

    states_t = torch.tensor(np.array([s1,s2]), dtype = torch.float32)
    pi_t = torch.tensor(np.array([pi1,pi2]), dtype = torch.float32)
    z_t = torch.tensor(np.array([1.0,-1.0]), dtype = torch.float32)

    trainer.model.train()
    with torch.no_grad():
        logits, values = trainer.model(states_t)
        ref_v = ((values - z_t.unsqueeze(1))**2).mean().item()
        ref_p = -(pi_t * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean().item()

    assert not math.isnan(p_loss) and not math.isnan(v_loss)
    assert math.isclose(p_loss, ref_p, rel_tol=1e-5)
    assert math.isclose(v_loss, ref_v, rel_tol=1e-5)

    #Block B
    assert trainer.train([]) == (0.0, 0.0)
    assert trainer.train(buf[:1]) == (0.0,0.0)

    trainer.batch_size =4
    buf5 = buf*2 + [buf[0]]
    p5 , v5 = trainer.train(buf5)
    assert math.isfinite(p5) and math.isfinite(v5)

def test_train_overfits_synthetic_buffer(tmp_path):
    torch.manual_seed(0)
    np.random.seed(0)

    trainer = make_trainer(tmp_path, batch_size =8, epochs_per_iter=60)

    game = trainer.game

    #build 16 distinct synthetic (encoded_state,pi,z) samples
    buf =[]
    z_choices =[-1.0,0.0,1.0]

    for i in range(16):
        board = game.get_initial_state()
        board = game.get_next_state(board, i%9)
        if i>= 9:
            board = game.get_next_state(board, (i+1)%9)
        encoded = game.get_encoded_state(board)

        #varied legal soft pi target
        valid = game.get_valid_moves(board).astype(np.float32)
        legal_idx = np.where(valid ==1)[0]
        pi = np.zeros(9, dtype=np.float32)
        pi[legal_idx[0]] =0.7
        pi[legal_idx[1]] =0.3

        buf.append((encoded, pi, z_choices[i%3]))

    #compute dataset mean Shannon Entropy
    mean_entropy = float(np.mean([-np.sum(pi[pi>0] * np.log(pi[pi>0])) for _,pi,_ in buf]))

    before = next(trainer.model.parameters()).detach().clone()
    p_loss, v_loss = trainer.train(buf) # 60 epochs to overfit
    trainer.epochs_per_iter = 1         # 1 epoch to test
    p_loss, v_loss = trainer.train(buf) 

    assert not torch.equal(before, next(trainer.model.parameters()).detach())
    assert trainer.model.training is True
    assert v_loss <0.02
    assert p_loss - mean_entropy <0.05

def test_checkpoint_roundtrip_model_and_optimizer(tmp_path):
    trainer = make_trainer(tmp_path, batch_size =4, epoch_per_iter=1)
    game = trainer.game

    #Running one training step so AdamW allocated exp_avg/exp_avg_sq and BatchNorm updates running stats
    board = game.get_initial_state()
    s = game.get_encoded_state(board)
    pi = np.full(9, 1.0/9, dtype=np.float32)
    dummy_4 = [(s,pi,1.0), (s,pi,-1.0),(s,pi,0.0),(s,pi,1.0)]
    trainer.train(dummy_4)

    #save checkpoint and verify atomic write on disk
    trainer.save_checkpoint(iteration=3)
    ckpt_path = tmp_path / "model_iter_3.pt"    #pathlib.Path overloads the / operator to join paths clearly
    assert ckpt_path.exists()                   
    assert list(tmp_path.glob("*.tmp")) == []   #glob searches for any file in that path, and returns a generator

    # load into a fresh trainer
    loaded = make_trainer(tmp_path)
    next_iter = loaded.load_checkpoint(str(ckpt_path))
    assert next_iter == 4


    # verify model weights, biases, and BatchNorm buffers
    orig_model_sd = trainer.model.state_dict()
    loaded_model_sd = loaded.model.state_dict()
    assert orig_model_sd.keys() == loaded_model_sd.keys()
    for key in orig_model_sd:
        torch.testing.assert_close(loaded_model_sd[key], orig_model_sd[key])

    #verify AdamW momentum state
    orig_opt_state = trainer.optimizer.state_dict()["state"]
    loaded_opt_state = loaded.optimizer.state_dict()["state"]
    assert len(loaded_opt_state) > 0
    assert orig_opt_state.keys() == loaded_opt_state.keys()
    for param_id in orig_opt_state:
        for stat_name, orig_val in orig_opt_state[param_id].items():
            torch.testing.assert_close(loaded_opt_state[param_id][stat_name], orig_val)

def test_learn_mode_discipline_buffer_and_resume(tmp_path):
    #two iteration run
    modes_during_search = []
    mcts = ScriptedMCTS([0,3,1,4,2], on_search = lambda:modes_during_search.append(trainer.model.training))
    trainer = make_trainer(tmp_path, mcts = mcts, num_iterations=2, games_per_iter =2, buffer_size=8,batch_size=4,epochs_per_iter=1)

    trainer.learn()

    assert len(modes_during_search) == 20
    assert all(m is False for m in modes_during_search)
    assert trainer.model.training is True
    assert len(trainer.memory) == 8
    assert (tmp_path / "model_iter_0.pt").exists()
    assert (tmp_path / "model_iter_1.pt").exists()

    #Part B: Resume skip earlier iter check
    resumed_searches = 0
    def count_search():
        nonlocal resumed_searches
        resumed_searches += 1
    resumed_mcts = ScriptedMCTS([0,3,1,4,2], on_search = count_search)
    resumed = make_trainer(
        tmp_path,
        mcts=resumed_mcts,
        num_iterations=3,
        games_per_iter=2,
        buffer_size=8,
        batch_size=4,
        epochs_per_iter=1,
    ) 

    resumed.learn(resume_path=str(tmp_path / "model_iter_1.pt"))

    assert (tmp_path / "model_iter_2.pt").exists()
    assert resumed_searches == 10
