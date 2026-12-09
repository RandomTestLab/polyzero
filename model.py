import torch
import torch.nn as nn
import torch.nn.functional as F

class ResNet(nn.Module):
    def __init__(self, game, num_res_blocks ,C):
        super().__init__()
        self.game = game
        self.start_conv = nn.Conv2d(3, C, kernel_size = 3, padding=1, bias =False)
        self.start_bn = nn.BatchNorm2d(C)   
        self.backbone = nn.ModuleList( ResBlock(C) for _ in range(num_res_blocks))
        self.policy_conv = nn.Conv2d(C, 2, 1, bias = False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2* self.game.column_count * self.game.row_count, game.action_size)
        self.value_conv = nn.Conv2d(C, 1, 1, bias = False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(self.game.column_count * self.game.row_count, 64)
        self.value_fc2 = nn.Linear(64, 1)
        

    def forward(self, x):
        x = self.start_conv(x)
        x= F.relu(self.start_bn(x))
        for block in self.backbone: x = block(x)
        #policy
        p = self.policy_conv(x)
        p = torch.flatten(F.relu(self.policy_bn(p)), 1)
        p = self.policy_fc(p)
        #value
        v = self.value_conv(x)
        v = torch.flatten(F.relu(self.value_bn(v)), 1)
        v = F.relu(self.value_fc1(v))
        v = F.tanh(self.value_fc2(v))

        return p, v




class ResBlock(nn.Module):
    def __init__(self, C):      # C: num_hidden
        super().__init__()
        self.conv1 = nn.Conv2d(C, C, 3, padding = 1, bias = False)
        self.bn1 = nn.BatchNorm2d(C)
        self.conv2 = nn.Conv2d(C, C, 3, padding = 1, bias = False)
        self.bn2 = nn.BatchNorm2d(C)

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = F.relu(self.bn1(x))
        x = self.conv2(x)
        x = self.bn2(x)

        x = x + residual

        return F.relu(x)