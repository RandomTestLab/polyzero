import numpy as np


class TicTacToe:
    def __init__(self):
        self.row_count = 3
        self.column_count = 3
        self.action_size = self.row_count * self.column_count

    def get_initial_state(self):
        return np.zeros((self.row_count, self.column_count), dtype=np.int8)

    def get_next_state(self, state, action):
        next_state = state.copy()
        row, column = divmod(action, self.column_count) # computes a//b and a%b
        next_state[row, column] = 1
        return next_state

    def get_valid_moves(self, state):
        return (state.reshape(-1) == 0).astype(np.uint8) # converts state into 1d array, checks if they are 0. converts true and false valiues to 1,0s

    def check_win(self, state, action):
        if action is None:
            return False

        row, column = divmod(action, self.column_count)
        player = state[row, column]
        if player == 0:     #probably useless
            return False

        target = player * self.row_count
        return bool(
            np.sum(state[row, :]) == target
            or np.sum(state[:, column]) == target
            or np.sum(np.diag(state)) == target
            or np.sum(np.diag(np.fliplr(state))) == target
        )

    def get_value_and_terminated(self, state, action):
        if self.check_win(state, action):
            return 1, True
        if np.sum(self.get_valid_moves(state)) == 0:
            return 0, True
        return 0, False
    def get_encoded_state(self, state):
        return np.stack(
            (state == 1, state == 0, state == -1),
            axis=-3
        ).astype(np.float32)
    def flip_perspective(self, state):
        return state*-1