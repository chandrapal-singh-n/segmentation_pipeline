#Glass_Segmentation_Dataset
import os
import torch
from torch.utils.data import Dataset
from PIL import Image

class GlassSegmentationDataset(Dataset):
    def __init__(self, image_path, mask_path, transforms= None):
        super().__init__()
        self.images_directory = image_path
        self.masks_directory = mask_path
        self.transforms = transforms
        
        #images and masks 
        self.images= sorted(os.listdir(self.images_directory))
        self.masks = sorted(os.listdir(self.masks_directory))
        
    def __len__(self):
     return len(self.images)
 
    def __getitem__(self, index):
        img_path = os.path.join(self.images_directory , self.images[index])
        #print(img_path)
        mask_path = os.path.join(self.masks_directory, self.masks[index])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        
        if self.transforms:
           image_out= self.transforms(image)
           mask_out = self.transforms(mask)
           mask_out = (mask_out > 0).float()
           return image_out, mask_out
