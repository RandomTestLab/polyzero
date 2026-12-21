import random
import numpy as np
import torch

from connect_four import ConnectFour
from mcts import MCTS
from model import ResNet
from alpha_mcts import AMCTS


def make_agents(game, model1, model2=None):
    args = {
        "checkpoint_dir": "ckpt_Connect_Four",
        "games_per_iter": 60,
        "num_iterations": 20,
        "temp_threshold": 0,
        "temperature": 1.0,
        "buffer_size": 3000,
        "batch_size": 64,
        "epochs_per_iter": 4,
        "alpha": 0.7,
        "dirichlet_epsilon": 0.0,
        "c_puct": 1.5,
        "num_searches": 25
    }
    amcts = AMCTS(
        game,
        args,
        model1
    )
    #args["num_searches"]=150
    if model2 is not None:
        amcts2 = AMCTS(game,
                       args,
                       model2)
    vanilla_mcts = MCTS(game, {"C": 2.0, "num_searches": 150})

    def random_agent(canonical_state):
        valid = np.where(game.get_valid_moves(canonical_state) == 1)[0]
        return int(np.random.choice(valid))

    @torch.no_grad()
    def raw_net_agent(canonical_state):
        encoded = game.get_encoded_state(canonical_state)
        x = torch.from_numpy(encoded).unsqueeze(0)
        logits, _ = model(x)
        logits_np = logits.squeeze(0).cpu().numpy()
        valid = game.get_valid_moves(canonical_state)
        masked_logits = np.where(valid == 1, logits_np, -np.inf)
        return int(np.argmax(masked_logits))

    def amcts_agent(canonical_state):
        probs = amcts.search(canonical_state, add_noise=False)
        return int(np.argmax(probs))

    def vanilla_mcts_agent(canonical_state):
        probs = vanilla_mcts.search(canonical_state)
        return int(np.argmax(probs))

    def amcts2_agent(canonical_state):
        probs = amcts2.search(canonical_state, add_noise=False)
        return int(np.argmax(probs))
    if model2 is None:
        return raw_net_agent, amcts_agent, random_agent, vanilla_mcts_agent
    else:
        return raw_net_agent, amcts_agent, random_agent, vanilla_mcts_agent, amcts2_agent


def run_arena(game, agent_a, agent_b, num_games=50):
    assert num_games % 2 == 0, "Use an even number of games for color balance."
    stats = {1: [0, 0, 0], -1: [0, 0, 0]}  # color -> [W, D, L] for agent_a
    """     EVAL_OPENINGS = [
    (),        # Tests true move-1 opening choice
    (3, 3), (3, 2), (3, 1), (3, 0),  # Best P1 open vs. all 4 unique replies
    (2, 3), (2, 2), (2, 4), (2, 1),  # Second-best P1 open (draw lines)
    (1, 3), (1, 2), (1, 4),          # Off-center P1 (tests punishment)
    (0, 3), (0, 2), (0, 0),          # Edge P1 (tests punishment)
    ] """
    EVAL_OPENINGS = [
    # c1 = 0 (edge — theoretically P2 winning, tests OOD conversion & defense)
    (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),
    # c1 = 1 (outer — theoretically P2 winning)
    (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
    # c1 = 2 (off-center — theoretically drawn with best play)
    (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6),
    # c1 = 3 (center — theoretically P1 winning; c2 > 3 mirrors c2 < 3)
    (3, 0), (3, 1), (3, 2), (3, 3), 
    
    
    ]
    for i in range(num_games):
        a_color = 1 if i < num_games // 2 else -1
        state = game.get_initial_state()
        """         if i != 0 and i!=1:
            state = game.get_next_state(state, EVAL_OPENINGS[i//2][0])
            state = game.flip_perspective(state)
            state = game.get_next_state(state, EVAL_OPENINGS[i//2][1])
            state = game.flip_perspective(state) """

        current_player = 1

        while True:
            action = agent_a(state) if current_player == a_color else agent_b(state)
            state = game.get_next_state(state, action)
            value, is_terminal = game.get_value_and_terminated(state, action)

            if is_terminal:
                if value == 1:
                    if current_player == a_color:
                        stats[a_color][0] += 1  # agent_a win
                    else:
                        stats[a_color][2] += 1  # agent_a loss
                else:
                    stats[a_color][1] += 1      # draw
                break

            state = game.flip_perspective(state)
            current_player *= -1

    w1, d1, l1 = stats[1]
    w2, d2, l2 = stats[-1]
    return {
        "total": (w1 + w2, d1 + d2, l1 + l2),
        "as_+1": (w1, d1, l1),
        "as_-1": (w2, d2, l2),
    }


if __name__ == "__main__":
    np.random.seed(0)
    random.seed(0)
    torch.manual_seed(0)

    game = ConnectFour()
    model = ResNet(game, num_res_blocks=4, C=64)
    model2 = ResNet(game, num_res_blocks=4, C=64)
    ckpt = torch.load("c4_outputs/run_2/ckpt_c4/model_iter_119.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    ckpt2 = torch.load("c4_outputs/ckpt_c4/model_iter_57.pt", map_location="cpu", weights_only=True)
    model2.load_state_dict(ckpt2["model_state_dict"] if "model_state_dict" in ckpt2 else ckpt2)
    model.eval()
    model2.eval()

    raw_net, amcts_25, rand_bot, vanilla_bot, amcts57 = make_agents(game, model, model2)

    matchups = [
        ("Raw Net (sims=0) vs Random", raw_net, rand_bot),
        #("AMCTS (sims=25) vs Random", amcts_25, rand_bot),
        #("AMCTS (sims=25) vs Vanilla MCTS (150)", amcts_25, vanilla_bot),
        ("AMCTS (iter=119) vs AMCTS (iter=57)", amcts_25, amcts57)
    ]

    for label, a, b in matchups:
        res = run_arena(game, a, b, num_games=50)
        w, d, l = res["total"]
        total = w + d + l
        score = (w + 0.5 * d) / total if total > 0 else 0.0
        print(f"{label:38s} | Score: {score:6.1%} | Total W/D/L: {w:2d}/{d:2d}/{l:2d} | as +1: {res['as_+1']} | as -1: {res['as_-1']}")