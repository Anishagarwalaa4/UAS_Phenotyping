import os
import torch
import torch.nn as nn
import inspect
from claymodel.model import Encoder
from Tile import IMAGE_SIZE

EMBED_DIM = 1024
NUM_CLASSES = 9
from config import CLAY_CKPT_PATH
BAND_WAVELENGTHS = [0.65, 0.56, 0.48, 0.842]
BAND_MEANS = [110.16, 115.41, 98.15, 139.04]
BAND_STDS = [47.23, 39.82, 35.43, 49.86]
GSD = 0.1
CLAY_INPUT_SIZE = 512

def build_encoder():
        encoder = Encoder(
            mask_ratio=0.0,
            shuffle=False,
            patch_size=8,
            dim=1024,
            depth=24,
            heads=16,
            dim_head=64,
            mlp_ratio=4.0,
        )
        checkpoint = torch.load(CLAY_CKPT_PATH, map_location='cpu', weights_only=False)
        clay_state_dict = checkpoint['state_dict']
        
        encoder_weights = {}
        for name, weight in clay_state_dict.items():
            if name.startswith("model.encoder"):
                new_name = name.removeprefix("model.encoder.")
                encoder_weights[new_name] = weight
        encoder.load_state_dict(encoder_weights, strict = True)
        print(f"loaded {len(encoder_weights)} pretrained Clay tensors")
        
        return encoder


class ClayBranch(nn.Module):
    def __init__(self, band_indicies):
        super().__init__()
        self.clay = build_encoder()
        waves = [BAND_WAVELENGTHS[i] for i in band_indicies]
        mean = [BAND_MEANS[i] / 255 for i in band_indicies]
        std = [BAND_STDS[i] / 255 for i in band_indicies]
        
        self.register_buffer("waves", torch.tensor(waves, dtype=torch.float32))
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, x):
        x = (x - self.mean)/self.std
        gsd = torch.tensor(GSD)
        zeros = torch.zeros(x.shape[0], 4, device=x.device)
        
        datacube = {
            "pixels": x,
            "time"  : zeros,
            "latlon": zeros,
            "gsd"   : gsd,
            "waves" : self.waves
        }
        encoder_output, *_ = self.clay(datacube)
        return encoder_output[:, 1:, :]
       
    
    
    
class EarlyFusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ClayBranch([0, 1, 2, 3])
        self.dropout = nn.Dropout(p=0.1)
        self.head = nn.Linear(EMBED_DIM, NUM_CLASSES)
        

    def forward(self, stacked_tensor):
          
        cls_token = self.encoder(stacked_tensor)
        
        x = self.dropout(cls_token)
        x = self.head(x)
        x = torch.topk(x, k=100, dim=1).values
        x = x.mean(dim=1)

        return x

class LateFusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_encoder = ClayBranch([0, 1, 2])
        self.nir_encoder = ClayBranch([3])
        self.dropout = nn.Dropout(p=0.1)
        self.head = nn.Linear(EMBED_DIM * 2, NUM_CLASSES)
    
    def forward(self, rgb_tensor, nir_tensor):
       
        rgb_cls_token  = self.rgb_encoder(rgb_tensor)
        nir_cls_token = self.nir_encoder(nir_tensor)
        
        cls_token = torch.cat((rgb_cls_token, nir_cls_token), dim = 2)

        x = self.dropout(cls_token)
        x = self.head(x)
        x = torch.topk(x, k=100, dim=1).values
        x = x.mean(dim=1)
        
        return x
    
def freeze_encoder(model):
    for name, param in model.named_parameters():
        if "encoder" in name:
            param.requires_grad = False
        if "head" in name:
            param.requires_grad = True

def unfreeze_encoder(model, fusion, num_blocks_to_unfreeze = 24):
    for name, param in model.named_parameters():
        param.requires_grad = False
        if "head" in name:
            param.requires_grad = True
        
    if (fusion == "early"):
        total_blocks = len(model.module.encoder.clay.transformer.layers)
        num_encoders = 1
    elif (fusion == "late"):
        total_blocks = len(model.module.rgb_encoder.clay.transformer.layers)
        num_encoders = 2
   
    num_blocks_to_unfreeze = num_blocks_to_unfreeze // num_encoders
    
    for name, param in model.named_parameters(): 
        for block_idx in range (total_blocks - num_blocks_to_unfreeze, total_blocks):
            if f"transformer.layers.{block_idx}." in name:
                param.requires_grad = True
                

if __name__ == "__main__":
    early_fusion_model = EarlyFusionModel()
    late_fusion_model = LateFusionModel()

    early_tensor = torch.rand(1, 4, 512, 512)
    early_fusion_output = early_fusion_model(early_tensor)

    late_rgb_tensor = torch.rand(1, 3, 512, 512)
    late_nir_tensor = torch.rand(1, 1, 512, 512)
    late_fusion_output = late_fusion_model(late_rgb_tensor, late_nir_tensor)

    print("Early Fusion Output Shape:", early_fusion_output.shape)
    print("Late Fusion Output Shape:", late_fusion_output.shape)



