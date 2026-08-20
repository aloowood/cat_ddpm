import os
import csv
import copy
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

from diffusion import GaussianDiffusion, UNet, DDIMSampler

# === Settings ===
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
EPOCHS = 150
LR = 2e-4
T = 1000
SAVE_DIR = "samples_diff"
CKPT_DIR = "checkpoints_diff"
GRID_STEPS = 1000
EMA_DECAY = 0.9999
LOG_EVERY = 100            # Print progress every 100 batches

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)


class CatDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        with open(csv_path, newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r["file"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        labels = torch.tensor(
            (int(r["breed_id"]), int(r["color_id"]), int(r["pattern_id"])),
            dtype=torch.long)
        return img, labels


def build_transforms():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])


class EMA:
    """Exponential Moving Average - a more stable copy of the model"""
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self):
        for p, s in zip(self.model.parameters(), self.shadow.parameters()):
            s.data.mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def forward(self, *args, **kwargs):
        return self.shadow(*args, **kwargs)


def train():
    # === Device info ===
    print("=" * 60)
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: Running on CPU - training will be very slow!")
    print("=" * 60)

    # === Dataset ===
    print("Loading dataset...")
    ds = CatDataset("labels_all.csv", build_transforms())
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)
    total_batches = len(dl)
    LR_HORIZON = 150 * total_batches

    def cosine_lr(step):
        """LR'i 2e-4'ten 1e-5'e yumuşakça düşürür"""
        min_lr, base_lr = 1e-5, 2e-4
        r = min(step / LR_HORIZON, 1.0)
        return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * r))
    print(f"Dataset loaded: {len(ds)} images, {total_batches} batches per epoch.")

    # === Model ===
    print("Building model...")
    diffusion = GaussianDiffusion(T=T).to(DEVICE)
    model = UNet().to(DEVICE)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    ema = EMA(model, decay=EMA_DECAY)
    print("Optimizer and EMA initialized.")

    # === Resume from checkpoint ===
    start_epoch = 0
    step = 0
    ckpt_path = os.path.join(CKPT_DIR, "latest.pt")
    if os.path.exists(ckpt_path):
        print(f"Resuming from checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        ema.shadow.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optim"])
        start_epoch = ckpt["epoch"]
        step = ckpt["step"]
        print(f"Resumed at epoch {start_epoch}, step {step}")

    # === Fixed prompts for grid ===
    fixed_b = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4], device=DEVICE)
    fixed_c = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0], device=DEVICE)
    fixed_p = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0], device=DEVICE)

    sampler = DDIMSampler(ema.shadow, diffusion)

    print("=" * 60)
    print(f"Starting training: {start_epoch} -> {EPOCHS} epochs")
    print("=" * 60)

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        epoch_loss = 0.0
        epoch_start = time.time()
        batch_start = time.time()

        print(f"\n>>> Epoch {epoch + 1}/{EPOCHS} started")

        for batch_idx, batch in enumerate(dl):
            x0, labels = batch
            x0 = x0.to(DEVICE)
            labels = labels.to(DEVICE)

            B = x0.shape[0]
            b = labels[:, 0]
            c = labels[:, 1]
            p = labels[:, 2]

            t = torch.randint(0, T, (B,), device=DEVICE)

            eps = torch.randn_like(x0)
            x_t = diffusion.q_sample(x0, t, eps)

            eps_pred = model(x_t, t, b, c, p)

            loss = F.mse_loss(eps_pred, eps)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ema.update()

            for g in optimizer.param_groups:
                g["lr"] = cosine_lr(step)

            epoch_loss += loss.item()
            step += 1

            # === Detailed progress every LOG_EVERY batches ===
            if (batch_idx + 1) % LOG_EVERY == 0:
                elapsed = time.time() - batch_start
                imgs_per_sec = LOG_EVERY * BATCH_SIZE / elapsed
                sec_per_batch = elapsed / LOG_EVERY

                mem_str = ""
                if torch.cuda.is_available():
                    mem_used = torch.cuda.memory_allocated() / 1e9
                    mem_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                    mem_str = f" | GPU mem: {mem_used:.1f}/{mem_total:.1f} GB"

                print(f"  [Epoch {epoch+1}] Batch {batch_idx + 1}/{total_batches} | "
                    f"Loss: {loss.item():.4f} | "
                    f"LR: {optimizer.param_groups[0]['lr']:.1e} | "
                    f"Last {LOG_EVERY} batches: {elapsed:.1f}s ({sec_per_batch:.2f}s/batch) | "
                    f"Speed: {imgs_per_sec:.1f} img/s{mem_str}")

                batch_start = time.time()

            # === Grid checkpoint ===
            if step % GRID_STEPS == 0:
                print(f"\n  [Step {step}] Generating sample grid...")
                grid_start = time.time()
                ema.shadow.eval()
                with torch.no_grad():
                    for x_final, x0_pred in sampler.sample(
                        (16, 3, 128, 128), fixed_b, fixed_c, fixed_p,
                        ddim_steps=50, guidance_scale=3.0
                    ):
                        pass
                    save_image(x_final * 0.5 + 0.5,
                              f"{SAVE_DIR}/step_{step:06d}.png",
                              nrow=4)
                ema.shadow.train()
                grid_time = time.time() - grid_start
                print(f"  [Step {step}] Grid saved to {SAVE_DIR}/step_{step:06d}.png ({grid_time:.1f}s)")

        # === Epoch summary ===
        avg_loss = epoch_loss / total_batches
        epoch_time = time.time() - epoch_start
        print(f"<<< Epoch {epoch + 1}/{EPOCHS} finished | "
              f"Avg Loss: {avg_loss:.4f} | "
              f"Time: {epoch_time:.1f}s ({epoch_time/60:.1f} min)")

        # === Save checkpoint ===
        torch.save({
            "epoch": epoch + 1,
            "step": step,
            "model": model.state_dict(),
            "ema": ema.shadow.state_dict(),
            "optim": optimizer.state_dict(),
        }, ckpt_path)
        print(f"  Checkpoint saved: {ckpt_path}")

        if (epoch + 1) % 10 == 0:
            ema_path = os.path.join(CKPT_DIR, f"ema_epoch_{epoch+1}.pt")
            torch.save(ema.shadow.state_dict(), ema_path)
            print(f"  EMA snapshot saved: {ema_path}")

    print("=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    train()