"""One optimizer step on two Linear weights; AdamW handles the biases."""
import torch
from torch import nn

from fast_yho import FastYHO


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8)).to(device)
    optimizer = FastYHO(model, lr=1e-3, rms=0.2)
    print("Fast-YHO layers:", optimizer.selected_layer_names)
    selected = {p for group in optimizer.param_groups for p in group["params"]}
    backup = torch.optim.AdamW([p for p in model.parameters()
                                if p.requires_grad and p not in selected], lr=1e-3)
    inputs = torch.randn(64, 16, device=device)
    targets = torch.randn(64, 8, device=device)
    optimizer.zero_grad()
    backup.zero_grad()
    with optimizer.capture_inputs():
        loss = (model(inputs) - targets).square().mean()
    loss.backward()
    optimizer.step()
    backup.step()
    print(f"{device} training loss before the update: {loss.item():.6f}")


if __name__ == "__main__":
    main()
