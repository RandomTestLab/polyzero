import numpy as np


class ConnectFour:
    def __init__(self):
        self.row_count = 6
        self.column_count = 7
        self.action_size = self.column_count

    def get_initial_state(self):
        return np.zeros((self.row_count, self.column_count), dtype=np.int8)

    def get_next_state(self, state, action):
        next_state = state.copy()
        row = 5 - np.count_nonzero(state[:, action])    # bottom most is row 5(counting from 0)
        next_state[row, action] = 1
        return next_state

    def get_valid_moves(self, state):
        return (state[0, :] == 0).astype(np.uint8)
    
    def check_win(self, state, action):
        if action is None:
            return False
        r = 6 - np.count_nonzero(state[:, action])    # bottom most is row 5(counting from 0)
        if r == 6:
            return False
        player = state[r, action]
        if player == 0:     #probably useless
            return False

        for dr, dc in ((0,1), (1,0), (1,1), (1,-1)):
            count = 1
            for sign in (1, -1):
                nr, nc = r + sign * dr, action + sign * dc
                while 0 <= nr < self.row_count and 0 <= nc < self.column_count and state[nr, nc] == player:
                    count += 1
                    nr += sign * dr      
                    nc += sign * dc
            if count >= 4:
                return True
        return False      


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

    def get_symmetries(self, state, pi):
        symm_state = state[:,::-1].copy()   # creates a new view with negative stride then copies it
        symm_pi = pi[::-1].copy()         # to create a normal one, as pytorch doesn't work with -ve strides

        return symm_state, symm_pi
