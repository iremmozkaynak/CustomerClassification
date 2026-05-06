
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class CustomerClassifier(nn.Module): 
    def __init__(self, in_features):
        super().__init__()

        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            
            nn.Linear(in_features=128, out_features=64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            
            nn.Linear(in_features=64, out_features=32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            
            nn.Linear(in_features=32, out_features=4),
        )
    def forward(self, x):
        return self.linear_layer_stack(x)   
            
