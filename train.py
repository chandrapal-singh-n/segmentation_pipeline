import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from datasets import GlassSegmentationDataset
from models import SimpleCNNSeg
import matplotlib.pyplot as plt
## define transforms (not much so i will use same for both train and validation)
torch.manual_seed(42)

def dice_score(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


transforms= transforms.Compose(
    [transforms.ToTensor()]
)
#-------------------

# Configuration

#-------------------

# IMG_PATH = r"D:\course\autograd_tur\segmentation\ds\glasses\train\images"
# MASK_PATH = r"D:\course\autograd_tur\segmentation\ds\glasses\train\masks"



IMG_PATH = r"D:\course\autograd_tur\segmentation\ds\Glass_Segmentation_Dataset\train\images"
MASK_PATH = r"D:\course\autograd_tur\segmentation\ds\Glass_Segmentation_Dataset\train\masks"
EPOCHS =50
BATCH_SIZE =32
LR= 1e-4

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# dataset and loader 

train_data = GlassSegmentationDataset(IMG_PATH,MASK_PATH,transforms=transforms)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)

#model and loss

model = SimpleCNNSeg(3,1).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

## trainng loop
train_loss =[]
train_dice=[] #acc
best_dice = 0.0
for epoch in range(EPOCHS):
    model.train()
    running_loss =0
    running_dice=0
    
    for images, masks in train_loader:
        images = images.to(device)
        masks = masks.to(device)
        
        output = model(images)
        loss = criterion(output,masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        running_dice +=dice_score(output,masks).item()
    avg_loss = running_loss/len(train_loader)
    avg_dice = running_dice/len(train_loader)
    train_loss.append(avg_loss)
    train_dice.append(avg_dice)
    print('--'*20)
    print(f'epoch {epoch+1}, loss {running_loss/len(train_loader)}')
    if avg_dice>best_dice:
        best_dice=avg_dice
        torch.save({
            "epoch":epoch+1,
            "model_state":model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_dice": best_dice
        },"checkpoint_simple_cnn.pth")
        torch.save(model.state_dict(),"best_model_simple_cnn.pth")
        print("best model saved!!")



epochs = range(1, EPOCHS + 1)
plt.subplot(1,2,1)
plt.plot(epochs,train_loss)
plt.xlabel('epoch')
plt.ylabel('loss')
plt.title('Training Loss vs Epoch')


plt.subplot(1,2,2)
plt.plot(epochs,train_dice)
plt.xlabel('epoch')
plt.ylabel('dice')
plt.title('Dice vs epoch')
plt.show()
