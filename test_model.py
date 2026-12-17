import torch
import torch.nn.functional as F
import pytest
from types import SimpleNamespace
from tictactoe import TicTacToe
import numpy as np
from model import ResNet
from model import ResBlock

@pytest.fixture
def game():
    return TicTacToe()

def test_resblock():
    x = ResBlock(64)
    out = x(torch.randn(4, 64, 3, 3))
    assert out.shape == (4, 64, 3, 3)
    assert not torch.isnan(out).any()

def test_resnet(game):
    model = ResNet(game , 4, 64)

    model.train()
    x=torch.randn(16, 3, 3, 3)
    policy, value = model(x)
    assert policy.shape == (16, 9)
    assert value.shape == (16, 1)
    loss = policy.sum() + value.sum()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None
    
    model.eval()

    with torch.no_grad():
        policy, value = model(torch.randn(1, 3, 3, 3))
    assert policy.shape == (1, 9)
    assert value.shape == (1, 1)

    model = ResNet(SimpleNamespace(row_count=6, column_count=7, action_size=7) , 4, 64)

    model.train()
    x=torch.randn(16, 3, 6, 7)
    policy, value = model(x)
    assert policy.shape == (16, 7)
    assert value.shape == (16, 1)

    assert    sum(p.numel() for p in ResNet(game, 4, 64).parameters()) > sum(p.numel() for p in ResNet(game, 0, 64).parameters())


def test_overfit_resnet(game):
    torch.manual_seed(44)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(game, 4, 64).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3, weight_decay=0)
    
    state1 = torch.tensor([[1, 1, 0],
                   [-1, -1, 0],
                   [0, 0, 0]])  #1
    state1 = game.get_encoded_state(state1)
    state2 = torch.tensor([[1, 1, -1],
                   [1, -1, 0],
                   [-1, 0, -1]])    #-1
    state2 = game.get_encoded_state(state2)
    state3 =torch.tensor([[1, 1, -1],
                   [-1, -1, 1],
                   [-1, 1, 0]]) #0
    state3 = game.get_encoded_state(state3)
    
    state4 =torch.tensor([[1, 1, -1],
                   [-1, -1, 1],
                   [1, 1, 0]])  #1
    state4 = game.get_encoded_state(state4)
    state = np.stack(
                (state1, state2, state3, state4)
            ).astype(np.float32)

    state = torch.tensor(np.stack(
                (state1, state2, state3, state4)
            ),dtype = torch.float32)
    target_policies= torch.tensor([[0,0,1,0,0,0,0,0,0],
                               [0,0,0,0,0,1,0,0,0],
                               [0,0,0,0,0,0,0,0,1],
                               [0,0,0,0,0,0,0,0,1]], dtype= torch.float32)
    target_values = torch.tensor([[1],[-1],[0],[1]], dtype = torch.float32)
    for i in range(200):
        optimizer.zero_grad()
        policy_logits, value = model(state)
        
        policy_loss = F.cross_entropy(policy_logits, target_policies)
        value_loss = F.mse_loss(value, target_values)

        loss = policy_loss + value_loss
        loss.backward()

        optimizer.step()

    model.eval()
    with torch.no_grad():
        policy_logits, value = model(state)
        
        policy_loss = F.cross_entropy(policy_logits, target_policies)
        value_loss = F.mse_loss(value, target_values)

        loss = policy_loss + value_loss
    assert loss.item() < 0.16
    assert torch.equal(policy_logits.argmax(dim=1), target_policies.argmax(dim=1))
    assert torch.allclose(value, target_values, atol=0.1)