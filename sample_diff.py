import argparse
import torch
from torchvision.utils import save_image
from diffusion import GaussianDiffusion, UNet, DDIMSampler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# === breed ===
#  breed_id             breed
#         0        Abyssinian
#         1            Bengal
#         2            Birman
#         3            Bombay
#         4 British Shorthair
#         5      Egyptian Mau
#         6        Maine Coon
#         7           Persian
#         8           Ragdoll
#         9      Russian Blue
#        10           Siamese
#        11            Sphynx

# === color ===
#  color_id  color
#         0  black
#         1  white
#         2   gray
#         3 orange
#         4  brown

# === pattern ===
#  pattern_id  pattern
#           0    solid
#           1  bicolor
#           2 tricolor

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints_diff/ema_epoch_150.pt")
    p.add_argument("--breed", type=int, default=1)
    p.add_argument("--color", type=int, default=0)
    p.add_argument("--pattern", type=int, default=0)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="generated.png")
    args = p.parse_args()

    torch.manual_seed(args.seed)

    model = UNet().to(DEVICE)
    ckpt = torch.load(args.ckpt, map_location=DEVICE)
    if isinstance(ckpt, dict) and "ema" in ckpt:
        model.load_state_dict(ckpt["ema"])     # latest.pt formatı
    else:
        model.load_state_dict(ckpt)            # ema_epoch_X.pt formatı
    model.eval()

    diffusion = GaussianDiffusion().to(DEVICE)
    sampler = DDIMSampler(model, diffusion)

    b = torch.full((args.n,), args.breed, dtype=torch.long, device=DEVICE)
    c = torch.full((args.n,), args.color, dtype=torch.long, device=DEVICE)
    pat = torch.full((args.n,), args.pattern, dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        for x, x0 in sampler.sample((args.n, 3, 128, 128), b, c, pat,
                                    ddim_steps=args.steps,
                                    guidance_scale=args.guidance):
            pass

    save_image(x * 0.5 + 0.5, args.out, nrow=args.n)
    print(f"Saved {args.out}")

if __name__ == "__main__":
    main()