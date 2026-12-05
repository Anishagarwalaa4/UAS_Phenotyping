import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from skmultilearn.model_selection import iterative_train_test_split
from Tile import get_dataloaders, LABEL_TO_IDX
from Model import NUM_CLASSES, EarlyFusionModel, LateFusionModel, freeze_encoder, unfreeze_encoder
import sys

os.makedirs(MODEL_DIR, exist_ok=True)

sys.stdout.reconfigure(line_buffering=True)
if len(sys.argv) < 2 or sys.argv[1] not in ["early", "late"]:
    print("Usage: python3 Train.py [early|late]")
    sys.exit(1)

FUSION = sys.argv[1]
PHASE1_EPOCHS = 20
PHASE2_EPOCHS = 80
PHASE1_LR = 1e-4
PHASE2_LR = 5e-7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from config import REPO_DIR, MODEL_DIR

checkpoint_dir = os.path.join(REPO_DIR, "data")
model_dir = MODEL_DIR
train_split_path = os.path.join(checkpoint_dir, 'validation', 'train_split_labels.csv')
val_split_path = os.path.join(checkpoint_dir, 'validation', 'val_split_labels.csv')

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()

        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0)

        loss_pos = targets * (1 - p) ** self.gamma_pos * torch.log(p.clamp(min=self.eps))
        loss_neg = (1 - targets) * p_neg ** self.gamma_neg * torch.log((1 - p_neg).clamp(min=self.eps))

        return -(loss_pos + loss_neg).mean()
        
def find_best_thresholds(val_probs, val_labels, num_classes):
    best_thresholds = torch.zeros(num_classes)
    for c in range(num_classes):
        best_f1 = 0.0
        best_t = 0.5
        for t in torch.arange(0.05, 0.96, 0.05):
            preds_c = (val_probs[:, c] > t).float()
            tp = ((preds_c == 1) & (val_labels[:, c] == 1)).sum().item()
            fp = ((preds_c == 1) & (val_labels[:, c] == 0)).sum().item()
            fn = ((preds_c == 0) & (val_labels[:, c] == 1)).sum().item()
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t.item()
        best_thresholds[c] = best_t
    return best_thresholds
    
train_df = pd.read_csv(train_split_path)
val_df = pd.read_csv(val_split_path)
    
train_loader, val_loader = get_dataloaders(train_df, val_df, 16, FUSION)

print('Got dataloaders')

if FUSION == "early":
    model = EarlyFusionModel()
elif FUSION == "late":
    model = LateFusionModel()

model.to(DEVICE)
model = nn.DataParallel(model)

print('Model loaded')

class_counts = torch.zeros(NUM_CLASSES)

for label_str in train_df['label']:
    for label in label_str.split(','):
        class_counts[LABEL_TO_IDX[label]] += 1

total_images = len(train_df)
pos_weight = torch.sqrt((total_images - class_counts) / (class_counts + 1e-6))
pos_weight = torch.clamp(pos_weight, max=20.0)
pos_weight = pos_weight.to(DEVICE)

criterion = AsymmetricLoss()

freeze_encoder(model)

phase1_start_epoch = 0

optimizer = torch.optim.AdamW(model.parameters(), lr=PHASE1_LR, weight_decay = 0.01)
checkpoint_path = os.path.join(model_dir, f"{FUSION}_fusion_phase1_best.pt")

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    model.module.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    phase1_start_epoch = checkpoint['epoch'] + 1
    print(f"Resumed from epoch {checkpoint['epoch'] + 1}")

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PHASE1_EPOCHS, last_epoch=phase1_start_epoch-1)

phase1_best_val_loss = float('inf')
early_stop_counter = 0

scaler = torch.amp.GradScaler('cuda')

print('Started training - Phase 1')

for epoch in range(phase1_start_epoch, PHASE1_EPOCHS):
    model.train()
    running_training_loss = 0.0
    for batch in train_loader:
        if FUSION == "early":
            tile, labels = batch
            tile = tile.to(DEVICE)  
        elif FUSION == "late":
            rgb, nir, labels = batch
            rgb = rgb.to(DEVICE)
            nir = nir.to(DEVICE)

        labels = labels.to(DEVICE)
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda'):
            if FUSION == "early":
                logits = model(tile)
            elif FUSION == "late":
                logits = model(rgb, nir)
            loss = criterion(logits, labels)
            
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        
        running_training_loss += loss.item()

    avg_train_loss = running_training_loss / len(train_loader)
    
    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            if FUSION == "early":
                tile, labels = batch
                tile = tile.to(DEVICE)
            elif FUSION == "late":
                rgb, nir, labels = batch
                rgb = rgb.to(DEVICE)
                nir = nir.to(DEVICE)

            labels = labels.to(DEVICE)
            
            with torch.amp.autocast('cuda'):
                if FUSION == "early":
                    logits = model(tile)
                elif FUSION == "late":
                    logits = model(rgb, nir)
                loss = criterion(logits, labels)
            
            running_val_loss += loss.item()

    avg_val_loss = running_val_loss / len(val_loader)
    scheduler.step()
    print(f"Epoch {epoch+1}/{PHASE1_EPOCHS} — Train Loss: {avg_train_loss:.4f} — Val Loss: {avg_val_loss:.4f}")
    
    if avg_val_loss < phase1_best_val_loss:
        phase1_best_val_loss = avg_val_loss
        early_stop_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss' : avg_train_loss,
            'val_loss': avg_val_loss,
        }, os.path.join(model_dir, f"{FUSION}_fusion_phase1_best.pt"))
    else:
        early_stop_counter += 1
        if early_stop_counter >= 5:
            print(f"Early stopping phase 1 at epoch {epoch+1}")
            break


checkpoint = torch.load(os.path.join(model_dir, f"{FUSION}_fusion_phase1_best.pt"))
model.module.load_state_dict(checkpoint['model_state_dict'])

unfreeze_encoder(model, FUSION)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"{FUSION} trainable parameters: {trainable:,}")

model.dropout = nn.Dropout(p=0.3)

phase2_best_val_loss = float('inf')
early_stop_counter = 0

checkpoint_path = os.path.join(model_dir, f"{FUSION}_fusion_phase2_best.pt")
phase2_start_epoch = 0

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    model.module.load_state_dict(checkpoint['model_state_dict'])
    phase2_start_epoch = checkpoint['epoch'] + 1
    print(f"Resumed from epoch {checkpoint['epoch'] + 1}")


optimizer = torch.optim.AdamW(model.parameters(), lr=PHASE2_LR, weight_decay=0.01)

for param_group in optimizer.param_groups:
    param_group['initial_lr'] = PHASE2_LR

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PHASE2_EPOCHS, last_epoch=phase2_start_epoch-1)

print(f"Phase 2 LR: {PHASE2_LR} — starting at epoch {phase2_start_epoch}/{PHASE2_EPOCHS}")
print(f"Scheduler LR for this epoch: {scheduler.get_last_lr()[0]:.3e}")

print('Started training - Phase 2')

for epoch in range(phase2_start_epoch, PHASE2_EPOCHS):
    model.train()

    running_training_loss = 0.0
    for batch in train_loader:
        if FUSION == "early":
            tile, labels = batch
            tile = tile.to(DEVICE)  
        elif FUSION == "late":
            rgb, nir, labels = batch
            rgb = rgb.to(DEVICE)
            nir = nir.to(DEVICE)

        labels = labels.to(DEVICE)
        optimizer.zero_grad()

        with torch.amp.autocast('cuda'):
            if FUSION == "early":
                logits = model(tile)
            elif FUSION == "late":
                logits = model(rgb, nir)
            loss = criterion(logits, labels)
            
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_training_loss += loss.item()

    avg_train_loss = running_training_loss / len(train_loader)

    running_val_loss = 0.0
    model.eval()

    with torch.no_grad():
        for batch in val_loader:
            if FUSION == "early":
                tile, labels = batch
                tile = tile.to(DEVICE)
            
            elif FUSION == "late":
                rgb, nir, labels = batch
                rgb = rgb.to(DEVICE)
                nir = nir.to(DEVICE)
        
            labels = labels.to(DEVICE)
            
            with torch.amp.autocast('cuda'):
                if FUSION == "early":
                    logits = model(tile)
                elif FUSION == "late":
                    logits = model(rgb, nir)
                loss = criterion(logits, labels)
               
            running_val_loss += loss.item()

    avg_val_loss = running_val_loss / len(val_loader)
    scheduler.step()
    print(f"Epoch {epoch+1}/{PHASE2_EPOCHS} — Train Loss: {avg_train_loss:.4f} — Val Loss: {avg_val_loss:.4f}")
    
    
    if avg_val_loss < phase2_best_val_loss:
        phase2_best_val_loss = avg_val_loss
        early_stop_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss' : avg_train_loss,
            'val_loss': avg_val_loss,
        }, os.path.join(model_dir, f"{FUSION}_fusion_phase2_best.pt"))
    else:
        early_stop_counter += 1
        if early_stop_counter >= 8:
            print(f"Early stopping phase 2 at epoch {epoch+1}")
            break

checkpoint = torch.load(os.path.join(model_dir, f"{FUSION}_fusion_phase2_best.pt"))
model.module.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

model.eval()
all_labels = []
all_probabilities = []

with torch.no_grad():
    with torch.amp.autocast('cuda'):
        for batch in val_loader:
            if FUSION == "early":
                tile, labels = batch
                tile = tile.to(DEVICE)
            elif FUSION == "late":
                rgb, nir, labels = batch
                rgb = rgb.to(DEVICE)
                nir = nir.to(DEVICE)
    
            labels = labels.to(DEVICE)
        
            if FUSION == "early":
                logits = model(tile)
            elif FUSION == "late":
                logits = model(rgb, nir)
    
            probabilities = torch.sigmoid(logits)
            all_probabilities.append(probabilities.cpu())
            all_labels.append(labels.cpu())


all_labels = torch.cat(all_labels, dim=0)
all_probabilities = torch.cat(all_probabilities, dim=0)

thresholds_path = os.path.join(model_dir, f'{FUSION}_thresholds.pt')

if os.path.exists(thresholds_path):
    data = torch.load(thresholds_path)
    thresholds = data['thresholds']
    class_names = data['class_names']
    
    current_class_names = list(LABEL_TO_IDX.keys())
    assert class_names == current_class_names, "Thresholds may not align with current labels."
    
else: 
     thresholds = find_best_thresholds(all_probabilities, all_labels, NUM_CLASSES)
     torch.save({
     'thresholds': thresholds,
     'class_names': list(LABEL_TO_IDX.keys())
     }, thresholds_path)

predictions = (all_probabilities > thresholds).float()
all_predictions = predictions.numpy()
all_labels = all_labels.numpy()

predictions_df = pd.DataFrame(all_predictions, columns=list(LABEL_TO_IDX.keys()))
labels_df = pd.DataFrame(all_labels, columns=list(LABEL_TO_IDX.keys()))

predictions_df.to_csv(os.path.join(checkpoint_dir, 'validation', f"{FUSION}_fusion_predictions.csv"), index=False)
labels_df.to_csv(os.path.join(checkpoint_dir, 'validation', f"{FUSION}_fusion_labels.csv"), index=False)

print(f"Fusion mode: {FUSION}")
print(f"Best phase 1 val loss: {phase1_best_val_loss:.4f}")
print(f"Best phase 2 val loss: {phase2_best_val_loss:.4f}")
print(f"Best checkpoint: {os.path.join(model_dir, f'{FUSION}_fusion_phase2_best.pt')}")
print(f"Predictions saved to: {os.path.join(checkpoint_dir, 'validation', f'{FUSION}_fusion_predictions.csv')}")
print(f"Labels saved to: {os.path.join(checkpoint_dir, 'validation', f'{FUSION}_fusion_labels.csv')}")
