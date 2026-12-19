import numpy as np
import math
import torch

class Node:
    def __init__(self,game,args, state, parent=None,action_taken=None, prior = 0.0 ):
        self.game=game
        self.args=args
        self.state=state
        self.parent=parent
        self.action_taken=action_taken
        self.children=[]
        self.expandable_moves=game.get_valid_moves(state)
        self.visit_count=0
        self.value_sum=0
        self.prior = prior
    
    def is_fully_expanded(self):
        return len(self.children) > 0
    # value is from child perspective
    def get_puct(self, child):
        if child.visit_count >0:
            puct = -(child.value_sum/child.visit_count) + self.args["c_puct"] * child.prior * math.sqrt(self.visit_count)/(1+ child.visit_count)
        else:
            puct = self.args["c_puct"] * child.prior * math.sqrt(self.visit_count)/(1+ child.visit_count)
        return puct
    
    def select(self):
        puct_mx=-math.inf
        child=None
        for i in self.children:
            puct=self.get_puct(i)
            if puct > puct_mx:
                puct_mx=puct
                child=i
        return child

    def expand(self, policy):
        for action, prob in enumerate(policy):
            if prob > 0:
                self.expandable_moves[action] = 0
                child_state = self.game.get_next_state(self.state, action)

                child_state = self.game.flip_perspective(child_state)
                child = Node(self.game, self.args, child_state, self, action, prob)
                self.children.append(child)
        return



    def backpropagate(self , value: float):
        self.value_sum += value
        self.visit_count+=1

        if self.parent is not None:
            self.parent.backpropagate(-value)


class AMCTS:
    def __init__(self, game, args, model):
        self.game = game
        self.args = args
        self.model = model
    
    @property
    def device(self) -> torch.device:
        first_param = next(self.model.parameters(), None)
        return first_param.device if first_param is not None else torch.device("cpu")

    @torch.no_grad()
    def _evaluate(self, state, valid_moves):
        encoded = self.game.get_encoded_state(state)
        x = torch.from_numpy(encoded).unsqueeze(0).to(self.device)

        policy_logits, value = self.model(x)
        illegal_mask = torch.as_tensor(valid_moves == 0, dtype=torch.bool, device=self.device)
        policy = torch.softmax(policy_logits.masked_fill(illegal_mask, float("-inf")), dim=-1)

        return policy.squeeze(0).cpu().numpy(), value.item()   
    @torch.no_grad()
    def _evaluate_batch(self,states, valid_moves_list):
        encoded = self.game.get_encoded_state(np.asarray(states))
        x = torch.from_numpy(encoded).to(self.device)

        policy_logits, values = self.model(x)
        illegal_mask = torch.as_tensor(
            np.stack(valid_moves_list, axis = 0) == 0,
            dtype=torch.bool,
            device=self.device
            )
        policies = torch.softmax(policy_logits.masked_fill(illegal_mask, float("-inf")), dim=-1)

        return policies.cpu().numpy(), values.squeeze(-1).cpu().numpy()

    @torch.no_grad()
    def search_batch(self, spgs, add_noise: bool = False):
        self.model.eval()
        for spg in spgs:
            spg.root = Node(self.game, self.args, spg.state)

        policies, values = self._evaluate_batch(
            [spg.root.state for spg in spgs],
            [spg.root.expandable_moves for spg in spgs]
        )

        for i, spg in enumerate(spgs):
            policy = policies[i]
            if add_noise:
                legal_mask = spg.root.expandable_moves.astype(bool)
                noise = np.random.dirichlet([self.args["alpha"]] * int(legal_mask.sum()))
                eps = self.args["dirichlet_epsilon"]
                policy[legal_mask] = (1 - eps) * policy[legal_mask] + eps * noise
            spg.root.expand(policy)
            spg.root.backpropagate(float(values[i]))

        for i in range(0, self.args["num_searches"]):
            expandable_spgs = []
            for spg in spgs:
                node = spg.root
                while node.is_fully_expanded(): # keeps traversing the tree till we reach a terminal node
                    node = node.select()

                value, is_terminal = self.game.get_value_and_terminated(node.state, node.action_taken)

                if is_terminal: node.backpropagate(-value)
                else:   
                    spg.node = node
                    expandable_spgs.append(spg)

            if expandable_spgs:
                policies, values = self._evaluate_batch(
                    [spg.node.state for spg in expandable_spgs],
                    [spg.node.expandable_moves for spg in expandable_spgs]
                )

                for i, spg in enumerate(expandable_spgs):
                    spg.node.expand(policies[i])
                    spg.node.backpropagate(float(values[i]))      

        action_probs_batch = []
        for spg in spgs:
            action_probs = np.zeros(self.game.action_size, dtype = np.float32)

            for child in spg.root.children:
                action_probs[child.action_taken] = child.visit_count

            action_probs /= np.sum(action_probs)

            action_probs_batch.append(action_probs)
            spg.root = None
            spg.node = None

        return action_probs_batch      

    @torch.no_grad()
    def search(self, state, add_noise : bool = False):
        self.model.eval()

        root = Node(self.game, self.args, state)
        policy, value = self._evaluate(root.state, root.expandable_moves)        
        if add_noise:
            legal_mask = root.expandable_moves.astype(bool)
            noise = np.random.dirichlet([self.args["alpha"]] * int(legal_mask.sum()))
            eps = self.args["dirichlet_epsilon"]
            policy[legal_mask] = (1 - eps) * policy[legal_mask] + eps * noise

        root.expand(policy)
        root.backpropagate(value)
        

        for i in range(0, self.args["num_searches"]):
            node = root
            while node.is_fully_expanded(): # keeps traversing the tree till we reach a terminal node
                node = node.select()

            value, is_terminal = self.game.get_value_and_terminated(node.state, node.action_taken)

            if not is_terminal:
                policy, value = self._evaluate(node.state, node.expandable_moves)        
                node.expand(policy)
            if is_terminal: node.backpropagate(-value)
            else:   node.backpropagate(value)


        action_probs = np.zeros(self.game.action_size, dtype = np.float32)

        for child in root.children:
            action_probs[child.action_taken] = child.visit_count

        action_probs /= np.sum(action_probs)

        return action_probs
