import torch
import torch.nn as nn
class ChessNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(18 , 64, 3 ,1 ,1  )
        self.norm = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.res_blocks = nn.Sequential(ResidualBlock() ,ResidualBlock() ,ResidualBlock() ,ResidualBlock())
        self.policy_head = nn.Sequential(
            nn.Conv2d(64 , 2 , 1 ),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128, 4184)
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(64 , 1, 1),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 , 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh()
        )


    def forward(self, x ):
        x= self.conv1(x)
        x= self.norm(x)
        x= self.relu(x)
        x= self.res_blocks(x)
        policy =self.policy_head(x)
        value = self.value_head(x)
        return policy , value 

class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(64 , 64 , 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(64, 64 , 3 ,1 ,1 )
        self.bn2 = nn.BatchNorm2d(64)
    def forward(self , x ):
        identity = x 
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x += identity
        x = self.relu(x)
        return x 
        
