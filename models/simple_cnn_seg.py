import torch
import torch.nn as nn
import torch.nn as F

class SimpleCNNSeg(nn.Module):
    def __init__(self, input_channel,output_channel):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Conv2d(in_channels=input_channel, out_channels=32,kernel_size=3,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32,64,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.Conv2d(64, out_channels=output_channel, kernel_size=1)
            
        )
        
    def forward(self,x):
        x = self.feature(x)
            #x= torch.sigmoid(x)
        return x



# inp = torch.rand(4,3,256,256)
# model = SimpleCNNSeg(3,1)
# out = model(inp)
# print(out.shape)