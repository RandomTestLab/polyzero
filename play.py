import numpy as np
from tictactoe import TicTacToe
from mcts import MCTS


def print_board(display_state):
    shape = np.shape(display_state)
    for i in range(0, shape[0]):
        for j in range(0, shape[1]):
            ch=display_state[i, j]
            if ch == 1:
                print("X", end = "\t")
            elif ch == -1:
                print("O", end = "\t")
            else:
                print(i*shape[1]+ j, end = "\t")
        print()

def play_game(game, mcts, human_player):
    state = game.get_initial_state()
    current_player = 1
    is_terminal = False
    while not is_terminal:
        print_board(state * current_player)
        if human_player == current_player:
            valid_moves = game.get_valid_moves(state)

            while True:
                t = input("Your move (0-8): ").strip()
                if t.isdigit() and 0<=int(t)<len(valid_moves) and valid_moves[int(t)] == 1:
                    action=int(t)
                    break

        else:
            probs = mcts.search(state)
            print(np.round(probs.reshape(3,3),2))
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
    game = TicTacToe()
    mcts = MCTS(game, {"C":2.0, "num_searches": 500})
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
    