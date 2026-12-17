import numpy as np
from connect_four import ConnectFour
from mcts import MCTS


def print_board(state):
    symbols = {1: "X", -1: "O", 0: "."}
    print("\n  " + " ".join(str(c) for c in range(state.shape[1])))
    print(" +" + "--" * state.shape[1] + "+")
    for row in state:
        print(" | " + " ".join(symbols[int(cell)] for cell in row) + " |")
    print(" +" + "--" * state.shape[1] + "+")

def play_game(game, mcts, human_player):
    state = game.get_initial_state()
    current_player = 1
    is_terminal = False
    while not is_terminal:
        print_board(state * current_player)
        if human_player == current_player:
            valid_moves = game.get_valid_moves(state)

            while True:
                t = input("Your move (0-6): ").strip()
                if t.isdigit() and 0<=int(t)<len(valid_moves) and valid_moves[int(t)] == 1:
                    action=int(t)
                    break

        else:
            probs = mcts.search(state)
            print(np.round(probs,2))
            action = int(np.argmax(probs))
        
        state = game.get_next_state(state,action)

        value, is_terminal = game.get_value_and_terminated(state, action)
        if is_terminal:
            print_board(state * current_player)
            if value == 1:
                if current_player== human_player:
                    return "human"
                else:
                    return "mcts"
            else:
                return "draw"

        state = game.flip_perspective(state)
        current_player *= -1

if __name__ == "__main__":
    game = ConnectFour()
    mcts = MCTS(game, {"C":2.0, "num_searches": 10000})
    score={"human": 0, "mcts": 0, "draw": 0}

    print("You play as X")
    for i in range(1):
        print("Game ", i)
        winner =play_game(game, mcts, 1)
        print(f"Game {i + 1} result: {winner}")
        score[winner]+=1
    print("You play as O")
    for i in range(1):
        print("Game ", i)
        winner =play_game(game, mcts, -1)
        print(f"Game {i + 1} result: {winner}")
        score[winner]+=1
    print(score)
    