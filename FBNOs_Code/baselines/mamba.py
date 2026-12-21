import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

try:
    from time_model import Mamba_NO
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "time_model.py (which defines Mamba_NO) is not included in this archive; "
        "copy it from the original project directory before running this script."
    ) from exc


def get_args():
    parser = argparse.ArgumentParser(description="Static 2D operator training")
    parser.add_argument("--SEED", type=int, default=0)
    parser.add_argument("--grid_x", type=int, default=100, help="x-axis grid size")
    parser.add_argument("--grid_y", type=int, default=100, help="y-axis grid size")
    parser.add_argument("--N_train", type=int, default=100)
    parser.add_argument("--N_test", type=int, default=100)
    parser.add_argument("--num_epochs", type=int, default=1000, help="number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="minibatch size for SGD")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--model", type=str, default="Mamba_NO")
    parser.add_argument("--data2cuda", type=int, default=1)
    parser.add_argument("--alpha_train", type=float, default=4.0, help="alpha used for training data")
    parser.add_argument("--alpha_test", type=float, default=3.5, help="alpha used for test data")
    parser.add_argument("--tau", type=float, default=1.0, help="tau for GRF generator")
    parser.add_argument("--sigma", type=float, default=1.0, help="sigma for GRF generator")
    
    parser.add_argument('--test_visualized_log', type=str,
                        default="./logs/",
                        help='path to save the test comparison figure')
   
    parser.add_argument('--loss_log_dir', type=str,
                        default="./logs/",
                        help='path to save the training-loss log')
    args = parser.parse_args()
    print(args)
    return args


args = get_args()
SEED = args.SEED
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
np.random.seed(SEED)

os.makedirs(args.test_visualized_log, exist_ok=True)
os.makedirs(args.loss_log_dir, exist_ok=True)

# Import generator utilities.
repo_root = os.path.dirname(os.path.abspath(__file__))
sub_repo = os.path.join(repo_root, "DeepOMamba-main")
for p in [repo_root, sub_repo]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from generate_data_2d import generate, solve_poisson_2d


def generate_data_static_2d(N, grid_x, grid_y, seed, alpha, tau, sigma):
    # f: [N, grid_x, grid_y]
    f = generate(N=N, Nt=grid_x, Nx=grid_y, alpha=alpha, tau=tau, sigma=sigma, seed=seed, normalize=True)
    # u: [N, grid_x, grid_y]
    u = solve_poisson_2d(f)
    return u, f


y_train_grid, f_train_grid = generate_data_static_2d(
    args.N_train, args.grid_x, args.grid_y, seed=SEED,
    alpha=args.alpha_train, tau=args.tau, sigma=args.sigma
)
y_test_grid, f_test_grid = generate_data_static_2d(
    args.N_test, args.grid_x, args.grid_y, seed=SEED + 1,
    alpha=args.alpha_test, tau=args.tau, sigma=args.sigma
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_train_grid = torch.from_numpy(f_train_grid).float()
Y_train_grid = torch.from_numpy(y_train_grid).float()
X_test_grid = torch.from_numpy(f_test_grid).float()
Y_test_grid = torch.from_numpy(y_test_grid).float()

# User requested flattened input as (N, grid_x*grid_y, 1).
X_train_flat = X_train_grid.reshape(args.N_train, -1, 1)
y_train_flat = Y_train_grid.reshape(args.N_train, -1, 1)
X_test_flat = X_test_grid.reshape(args.N_test, -1, 1)
y_test_flat = Y_test_grid.reshape(args.N_test, -1, 1)

# Convert to one-step sequence so all existing models still work: (N, 1, io_dim).
X_train = X_train_flat.squeeze(-1).unsqueeze(1)
y_train = y_train_flat.squeeze(-1).unsqueeze(1)
X_test = X_test_flat.squeeze(-1).unsqueeze(1)
y_test = y_test_flat.squeeze(-1).unsqueeze(1)

if args.data2cuda:
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)
    Y_train_grid, Y_test_grid = Y_train_grid.to(device), Y_test_grid.to(device)

print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
print(Y_train_grid.shape, Y_test_grid.shape)
io_dim = args.grid_x * args.grid_y

model = Mamba_NO(d_model=256, n_layer=1, d_intermediate=0, input_dim=io_dim, output_dim=io_dim).to(device)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


print(f"Total number of parameters: {count_parameters(model)}")

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=args.lr)

lr_lambda = lambda epoch: 1 - epoch / args.num_epochs
if args.model in ["ST", "GT", "FT", "T", "GNOT"]:
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.num_epochs,
        div_factor=1e4,
        pct_start=0.2,
        final_div_factor=1e4,
    )
else:
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

train_dataset = TensorDataset(X_train, y_train, Y_train_grid)
train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True)
test_dataset = TensorDataset(X_test, y_test, Y_test_grid)
test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, shuffle=False)

loss_traj = []
for epoch in tqdm(range(args.num_epochs)):
    for data, targets, _ in train_loader:
        model.train()
        optimizer.zero_grad()
        data, targets = data.to(device), targets.to(device)
        outputs = model(data)
        loss = torch.linalg.vector_norm(outputs - targets) / torch.linalg.vector_norm(targets)
        loss.backward()
        optimizer.step()
        loss_traj.append(criterion(outputs, targets).item())

    scheduler.step()

    if (epoch + 1) % 100 == 0:
        output_test, label_test, output_grid, label_grid = [], [], [], []

        for data, targets, targets_grid in train_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            output_test.append(outputs.detach().cpu())
            label_test.append(targets.detach().cpu())
            pred_grid = outputs.squeeze(1).reshape(outputs.size(0), args.grid_x, args.grid_y)
            output_grid.append(pred_grid.detach().cpu())
            label_grid.append(targets_grid.detach().cpu())

        output_test = torch.cat(output_test, 0)
        label_test = torch.cat(label_test, 0)
        error_train = torch.norm((output_test - label_test).reshape(-1)) / torch.norm(label_test.reshape(-1))

        output_grid = torch.cat(output_grid, 0)
        label_grid = torch.cat(label_grid, 0)
        error_train_grid = torch.norm((output_grid - label_grid).reshape(-1)) / torch.norm(label_grid.reshape(-1))

        output_test, label_test, output_grid, label_grid = [], [], [], []

        for data, targets, targets_grid in test_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            output_test.append(outputs.detach().cpu())
            label_test.append(targets.detach().cpu())
            pred_grid = outputs.squeeze(1).reshape(outputs.size(0), args.grid_x, args.grid_y)
            output_grid.append(pred_grid.detach().cpu())
            label_grid.append(targets_grid.detach().cpu())

        output_test = torch.cat(output_test, 0)
        label_test = torch.cat(label_test, 0)
        error_test = torch.norm((output_test - label_test).reshape(-1)) / torch.norm(label_test.reshape(-1))

        output_grid = torch.cat(output_grid, 0)
        label_grid = torch.cat(label_grid, 0)
        error_test_grid = torch.norm((output_grid - label_grid).reshape(-1)) / torch.norm(label_grid.reshape(-1))

        print(f"Epoch {epoch+1}, Train: {error_train.item():.3e} {error_train_grid.item():.3e}, Test: {error_test.item():.3e} {error_test_grid.item():.3e}")

loss_traj = np.asarray(loss_traj)
filename = f"RD_Static2D_Model={args.model}_Seed={args.SEED}.txt"
loss_save_path = os.path.join(args.loss_log_dir, filename)
np.savetxt(loss_save_path, loss_traj)
print(f"Training-loss log saved to: {loss_save_path}")

model.eval()
rand_idx = np.random.randint(0, args.N_test)
with torch.no_grad():
    x_one = X_test[rand_idx:rand_idx + 1].to(device)
    pred_one = model(x_one).squeeze(0).squeeze(0).reshape(args.grid_x, args.grid_y)

f_one = X_test_grid[rand_idx].detach().cpu().numpy()
u_true_one = Y_test_grid[rand_idx].detach().cpu().numpy()
u_pred_one = pred_one.detach().cpu().numpy()
u_err_one = np.abs(u_pred_one - u_true_one)

fig, axs = plt.subplots(1, 4, figsize=(18, 4))
im0 = axs[0].imshow(f_one, cmap="viridis", origin="lower")
axs[0].set_title("Input f")
fig.colorbar(im0, ax=axs[0], fraction=0.046)

im1 = axs[1].imshow(u_true_one, cmap="viridis", origin="lower")
axs[1].set_title("True u")
fig.colorbar(im1, ax=axs[1], fraction=0.046)

im2 = axs[2].imshow(u_pred_one, cmap="viridis", origin="lower")
axs[2].set_title("Pred u")
fig.colorbar(im2, ax=axs[2], fraction=0.046)

im3 = axs[3].imshow(u_err_one, cmap="magma", origin="lower")
axs[3].set_title("|Pred - True|")
fig.colorbar(im3, ax=axs[3], fraction=0.046)

for ax in axs:
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
fig_name = f"RD_Static2D_random_test_Model={args.model}_Seed={args.SEED}.png"
fig_save_path = os.path.join(args.test_visualized_log, fig_name)
plt.savefig(fig_save_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Test figure saved to: {fig_save_path} (sample index={rand_idx})")