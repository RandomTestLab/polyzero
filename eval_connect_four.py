import torch
from connect_four import ConnectFour
from alpha_mcts import AMCTS
from model import ResNet
from trainer import SelfPlayTrainer
import random
import numpy as np
POSITIVE_PROBES = [('empty_board', [], 3, 1),
              ('win_v', [3,4,3,4,3,2], 3 , 0.5),
              ('win_h',[3,2,4,1,5,1], 6, 0.5),
              ('win_diag',[3,2,4,5,5,3,4,4,5], 5, 0.5),
              ('block_h',[3,2,4,1,5], 6, None),
              ('block_diag', [3, 2, 4, 5, 5, 3, 4, 4, 5, 0], 3, None),
              ('win_over_block', [3,4,3,4,3,4], 3, 0.5)]
TRAP_PROBE =("gravity_trap", [1,0,0,2,1,6,2],3) # forbidden col
def _replay_canonical(game,moves):
    s = game.get_initial_state()
    for c in moves:
        assert game.get_valid_moves(s)[c] == 1, f"Illegal col{c}"
        s = game.get_next_state(s, c)
        assert not game.check_win(s, c), f"Premature win at col{c}"
        s = game.flip_perspective(s)
    return s
@torch.no_grad()
def c4():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    game = ConnectFour()
    pos_boards = [_replay_canonical(game, m) for _, m, _, _ in POSITIVE_PROBES]
    trap_board = _replay_canonical(game, TRAP_PROBE[1])
    sym_idx = 3 #win_diag, asymmetric
    boards = pos_boards + [trap_board, pos_boards[sym_idx][:,::-1].copy()]

    ckpt = torch.load("c4_outputs/ckpt_c4/model_iter_199.pt",map_location="cpu",weights_only=True)
    model = ResNet(game, num_res_blocks=4, C=64).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()


    encoded_state = torch.from_numpy(game.get_encoded_state(np.array(boards))).to(device)
    valid = np.array([game.get_valid_moves(b) for b in boards], dtype = bool)

    
    logits, values = model(encoded_state)
    logits = logits.masked_fill(~torch.from_numpy(valid).to(device), float("-inf"))
    pis = torch.softmax(logits, dim=-1).cpu().numpy()
    vs = values.squeeze(-1).cpu().numpy()
    
    k = len(POSITIVE_PROBES)
    targets = [col for _,_,col,_ in POSITIVE_PROBES]
    val_checks = [(i, t) for i, (_,_,_,t) in enumerate(POSITIVE_PROBES) if t is not None]
    trap_col = TRAP_PROBE[2] 

    b2 = game.get_next_state(game.get_initial_state(), 2) * -1
    b4 = game.get_next_state(game.get_initial_state(), 4) * -1
    assert np.array_equal(b2[:, ::-1], b4)
    states = game.get_encoded_state(np.asarray([b2,b4]))
    logits,_ = model(torch.tensor(states))
    prior = torch.softmax(logits, dim=-1).cpu().numpy()
    print(prior[0],prior[1])
    # Run model.eval() on [b2, b4] and print both priors

    return {
        "top1_acc": sum(int(pis[i].argmax() == targets[i]) for i in range(k)) /k,#coarse, Higher is better
        "target_mass": float(np.mean([pis[i, targets[i]] for i in range(k)])),#finer higher is better
        "trap_mass": float(pis[k, trap_col]),    #sucidal column probability, lower is better
        "trap_avoided": bool(pis[k].argmax() != trap_col),
        "val_acc": sum(int(vs[i] > t) for i, t in val_checks) / len(val_checks), #higher is better
        "sym_pi_err": float(np.abs(pis[k+1] - pis[sym_idx][::-1]).sum()),
        "sym_v_err": float(abs(float(vs[k +1] - float(vs[sym_idx]))))
    }

    
if __name__ == "__main__":
    res = c4()
    print(
    f"Probes (sims=0) | Top-1: {res['top1_acc']:5.1%} | Mass: {res['target_mass']:.3f} "
    f"| Trap: {res['trap_mass']:.3f} | Val: {res['val_acc']:5.1%} "
    f"| Sym(pi/v): {res['sym_pi_err']:.3f}/{res['sym_v_err']:.3f}"
    )
