import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms




IMAGE_SIZE  = 512
NUM_CLASSES = 9


from config import DATA_DIR, SPLITS_DIR

data_dir = DATA_DIR

base_dir = SPLITS_DIR

train_df = pd.read_csv(os.path.join(base_dir, "train_split_labels.csv"))
val_df = pd.read_csv(os.path.join(base_dir, "val_split_labels.csv"))

LABEL_TO_IDX = {
    
    "double_plant":       0,
    "drydown":            1,
    "endrow":             2,
    "nutrient_deficiency":3,
    "planter_skip":       4,
    "storm_damage":       5,
    "water":              6,
    "waterway":           7,
    "weed_cluster":       8,
}

train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(90),
    
])

val_transforms = transforms.Compose([])


def split_rgb(arr):
    return arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] 

def normalize_band(arr):
    arr = arr.astype(np.float32)/255
    return arr

def load_tile(r, g, b, nir):
    r = normalize_band(r)
    g = normalize_band(g)
    b = normalize_band(b)
    nir = normalize_band(nir)
    return np.stack([r, g, b, nir], axis=0)

class Agriculutral_Dataset(Dataset):
    def __init__(self, df, mode, fusion):
        self.df = df
        self.mode = mode
        self.fusion = fusion
        self.filenames = self.df["filename"].values
        self.labels = self.df["label"].values
        
        self.rgb_dir = os.path.join(data_dir, self.mode, "images", "rgb" )
        self.nir_dir = os.path.join(data_dir, self.mode, "images", "nir")
        
        if self.mode == "train":
            self.transforms = train_transforms
        elif self.mode == "val":
            self.transforms = val_transforms
    
    def __len__(self):
        return len(self.filenames)
    
    def __getitem__(self, idx):
        filename = self.filenames[idx]
        rgb_image = np.array(Image.open(os.path.join(self.rgb_dir, filename + ".jpg")))
        nir_image = np.array(Image.open(os.path.join(self.nir_dir, filename + ".jpg")))   
        
        r, g, b = split_rgb(rgb_image)
        tile_tensor = torch.from_numpy(load_tile(r, g, b, nir_image))
        
        tile_tensor = self.transforms(tile_tensor)
        label_tensor = torch.zeros(NUM_CLASSES)
        
        label_idx_list = []
        for label in self.labels[idx].split(","):
            label_idx_list.append(LABEL_TO_IDX[label])
        
        for label_idx in label_idx_list:
            label_tensor[label_idx] = 1
        
        if self.fusion == "early":
            return tile_tensor, label_tensor
        
        if self.fusion == "late":
            rgb_tensor = tile_tensor[:3, :, :]
            nir_tensor = tile_tensor[3:, :, :]
            return rgb_tensor, nir_tensor, label_tensor        
    
def get_sampler(train_df):
    class_counts = dict.fromkeys(LABEL_TO_IDX.keys(), 0)
        
    for label_str in train_df["label"]:
        for label in label_str.split(","):
            class_counts[label] += 1
    
    class_weights = {}
    for label, count in class_counts.items():
            class_weights[label] = np.float32((1.0/count) ** 0.5)
    
    image_weights = []  

    for filename, label_str in zip(train_df["filename"], train_df["label"]):
        image_weight = np.float32(0)  
       
        for label in label_str.split(","):
                image_weight += class_weights[label]
                
        image_weights.append(image_weight)
    
    return WeightedRandomSampler(weights=image_weights, num_samples=len(image_weights), replacement=True)

def get_dataloaders(train_df, val_df, batch_size, fusion,):
    train_dataset = Agriculutral_Dataset(train_df, mode="train", fusion=fusion)
    val_dataset = Agriculutral_Dataset(val_df, mode="val", fusion=fusion)

    sampler = get_sampler(train_df)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=20, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=20, pin_memory=True, persistent_workers=True)
    
    return train_loader, val_loader




