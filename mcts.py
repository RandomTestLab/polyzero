import numpy as np
import math
class Node:
    def __init__(self,game,args, state, parent=None,action_taken=None ):
        self.game=game
        self.args=args
        self.state=state
        self.parent=parent
        self.action_taken=action_taken
        self.children=[]
        self.expandable_moves=game.get_valid_moves(state)
        self.visit_count=0
        self.value_sum=0
    
    def is_fully_expanded(self):    # len children >0 as ended game has 0 children, search might try to select node from ended game
        return (np.sum(self.expandable_moves) == 0 and len(self.children) >0)
    
    def get_ucb(self, child):
        ucb = child.value_sum/child.visit_count + self.args["C"]*math.sqrt(math.log(self.visit_count)/child.visit_count)
        return ucb
    
    def select(self):
        ucb_mx=-math.inf
        child=None
        for i in self.children:
            ucb=self.get_ucb(i)
            if ucb > ucb_mx:
                ucb_mx=ucb
                child=i
        return child

    def expand(self):
        action = np.random.choice(np.where(self.expandable_moves == 1)[0])

        self.expandable_moves[action] = 0
        child_state = self.game.get_next_state(self.state,action)

        child_state = self.game.flip_perspective(child_state)
        child = Node(self.game, self.args, child_state, self, action)
        self.children.append(child)
        return child

    def simulate(self):
        value, is_terminal = self.game.get_value_and_terminated(self.state, self.action_taken)
        if is_terminal:
            return value
        rollout_state=self.state.copy()
        rollout_player = 1
        while not is_terminal:
            action = np.random.choice(np.where(self.game.get_valid_moves(rollout_state) == 1)[0])
            rollout_state =  self.game.get_next_state(rollout_state, action)
            value, is_terminal = self.game.get_value_and_terminated(rollout_state, action)

            if is_terminal:
                if rollout_player == 1:
                    return -value
                else:
                    return value
            rollout_state = self.game.flip_perspective(rollout_state)
            rollout_player *= -1

    def backpropagate(self , value: float):
        self.value_sum += value
        self.visit_count+=1

        if self.parent is not None:
            self.parent.backpropagate(-value)


class MCTS:
    def __init__(self, game, args):
        self.game = game
        self.args = args

    def search(self, state):
        root = Node(self.game, self.args, state)

        for i in range(0, self.args["num_searches"]):
            node = root
            while node.is_fully_expanded(): # keeps traversing the tree till we reach a terminal node
                node = node.select()

            value, is_terminal = self.game.get_value_and_terminated(node.state, node.action_taken)

            if not is_terminal:
                node = node.expand()
                value = node.simulate()

            node.backpropagate(value)

        action_probs = np.zeros(self.game.action_size, dtype = np.float32)

        for child in root.children:
            action_probs[child.action_taken] = child.visit_count

        action_probs /= np.sum(action_probs)

        return action_probs
