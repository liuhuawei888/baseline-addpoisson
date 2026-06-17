import os
import argparse

from datasets import SHD_dataloaders, SSC_dataloaders, GSC_dataloaders
from best_config_SHD import Config
from snn_delays import SnnDelays
import torch
from snn import SNN
import utils

# ----- 命令行参数 -----
parser = argparse.ArgumentParser(description='SNN-Delays Training')
parser.add_argument('--gpu', type=int, default=1, help='GPU ID to use (default: 0)')
parser.add_argument('--cpu', action='store_true', help='Force CPU mode')
args = parser.parse_args()

if args.cpu or not torch.cuda.is_available():
    device = torch.device("cpu")
else:
    device = torch.device(f"cuda:{args.gpu}")
print(f"\n=====> Device = {device} \n\n")

config = Config()

if config.model_type == 'snn':
    model = SNN(config).to(device)
else:
    model = SnnDelays(config).to(device)

if config.model_type == 'snn_delays_lr0':
    model.round_pos()


print(f"===> Dataset    = {config.dataset}")
print(f"===> Model type = {config.model_type}")
print(f"===> Model size = {utils.count_parameters(model)}\n\n")


if config.dataset == 'shd':
    from torch.utils.data import DataLoader, random_split
    
    # SHD: 官方只提供 train 和 test 划分
    train_val_loader, test_loader = SHD_dataloaders(config)
    
    # 从官方训练集中划分 80% 训练 / 20% 验证
    dataset = train_val_loader.dataset
    total_size = len(dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    
    train_subset, val_subset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=train_val_loader.collate_fn,
        num_workers=4
    )
    valid_loader = DataLoader(
        val_subset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=train_val_loader.collate_fn,
        num_workers=4
    )
    print(f"[SHD] Train={train_size}, Valid={val_size}, Test={len(test_loader.dataset)}")
elif config.dataset == 'ssc':
    train_loader, valid_loader, test_loader = SSC_dataloaders(config)
elif config.dataset == 'gsc':
    train_loader, valid_loader, test_loader = GSC_dataloaders(config)
else:
    raise Exception(f'dataset {config.dataset} not implemented')


# SHD focus regime: train/eval primarily on lam <= 0.5.
config.augment = True
config.poisson_train_lam_mode = 'uniform'
config.poisson_train_lam_min = 0.0
config.poisson_train_lam_max = 0.5
config.poisson_train_curriculum = True
config.poisson_train_lam_floor = 0.0
config.poisson_train_lam_stage1_max = 0.2
config.poisson_train_lam_stage2_max = 0.35
config.poisson_train_lam_stage3_max = 0.5
config.poisson_train_stage1_ratio = 0.1
config.poisson_train_stage2_ratio = 0.3
config.use_poisson_in_eval = True
config.poisson_eval_lam = 0.3
config.use_poisson_focus_selection = False
config.poisson_focus_lams = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

print(
    f"bosongqiangdu: {config.poisson_noise_lam}, "
    f"augment={config.augment}, "
    f"train_lam_mode={getattr(config, 'poisson_train_lam_mode', 'fixed')}, "
    f"train_lam_range=[{getattr(config, 'poisson_train_lam_min', 0.0)}, {getattr(config, 'poisson_train_lam_max', 1.0)}], "
    f"eval_lam={getattr(config, 'poisson_eval_lam', 0.0)}, "
    f"focus_lams={getattr(config, 'poisson_focus_lams', [])}"
)

model.train_model(train_loader, valid_loader, test_loader, device)
# 1. Load best model (Best_ACC)
best_model_path = config.save_model_path.replace('REPL', 'Best_ACC')
newline = chr(10)
print(f"{newline}[Test] Loading best ACC model: {best_model_path}")
model.load_state_dict(torch.load(best_model_path, map_location=device))

# 2. Test noise robustness
test_lams = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
print(f"[Test] Noise robustness test, lam levels: {test_lams}")
noise_results = model.test_noise_robustness(test_loader, device, noise_levels=test_lams)

# 3. Save results to run_dir
if hasattr(model, 'run_dir'):
    model.plot_noise_robustness_curve(
        noise_results,
        save_path=os.path.join(model.run_dir, 'noise_robustness.png'),
        show=False, close=True
    )
    import json
    with open(os.path.join(model.run_dir, 'noise_robustness.json'), 'w') as f:
        json.dump({str(k): v for k, v in noise_results.items()}, f, indent=4)
    print(f"[Test] Results saved to {model.run_dir}")
