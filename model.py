import numpy as np
import wandb
import torch
import math
import json
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from config import Config
from utils import set_seed
from datasets import Augs
from tqdm import tqdm
from datetime import datetime
from uuid import uuid4
import matplotlib.pyplot as plt
import os

eventid = datetime.now().strftime('%Y%m-%d%H-%M%S-') + str(uuid4())

class Model(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.build_model()
        self.init_model()

        self.init_pos = []
        if self.config.model_type != 'snn':
            for i in range(len(self.blocks)):
                self.init_pos.append(np.copy(self.blocks[i][0][0].P.cpu().detach().numpy()))


    def optimizers(self):
        ##################################
        #  returns a list of optimizers
        ##################################
        optimizers_return = []

        if self.config.model_type in ['snn_delays', 'snn_delays_lr0', 'snn']:
            if self.config.optimizer_w == 'adam':
                optimizers_return.append(optim.Adam([{'params':self.weights, 'lr':self.config.lr_w, 'weight_decay':self.config.weight_decay},
                                                     {'params':self.weights_plif, 'lr':self.config.lr_w, 'weight_decay':self.config.weight_decay},
                                                     {'params':self.weights_bn, 'lr':self.config.lr_w, 'weight_decay':0}]))
            if self.config.model_type == 'snn_delays':
                if self.config.optimizer_pos == 'adam':
                    optimizers_return.append(optim.Adam(self.positions, lr = self.config.lr_pos, weight_decay=0))
        elif self.config.model_type == 'ann':
            if self.config.optimizer_w == 'adam':
                optimizers_return.append(optim.Adam(self.model.parameters(), lr = self.config.lr_w, betas=(0.9,0.999)))

        return optimizers_return




    def schedulers(self, optimizers):
        ##################################
        #  returns a list of schedulers
        #  if self.config.scheduler_x is none:  list will be empty
        ##################################
        schedulers_return = []

        if self.config.model_type in ['snn_delays', 'snn_delays_lr0','snn']:
            if self.config.scheduler_w == 'one_cycle':
                schedulers_return.append(torch.optim.lr_scheduler.OneCycleLR(optimizers[0], max_lr=self.config.max_lr_w,
                                                                             total_steps=self.config.epochs))
            elif self.config.scheduler_w == 'cosine_a':
                schedulers_return.append(torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[0],
                                                                                        T_max = self.config.t_max_w))

            if self.config.model_type == 'snn_delays':
                if self.config.scheduler_pos == 'one_cycle':
                    schedulers_return.append(torch.optim.lr_scheduler.OneCycleLR(optimizers[1], max_lr=self.config.max_lr_pos,
                                                                                total_steps=self.config.epochs))
                elif self.config.scheduler_pos == 'cosine_a':
                    schedulers_return.append(torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[1],
                                                                                        T_max = self.config.t_max_pos))

        elif self.config.model_type == 'ann':
            if self.config.scheduler_w == 'one_cycle':
                schedulers_return.append(torch.optim.lr_scheduler.OneCycleLR(optimizers[0], max_lr=self.config.max_lr_w,
                                                                             total_steps=self.config.epochs))

        return schedulers_return



    def aggregate_output(self, output):
        if self.config.loss == 'sum':
            p = torch.softmax(output, dim=2)
            return torch.sum(p, dim=0)
        elif self.config.loss == 'mean':
            return torch.mean(output, 0)
        elif self.config.loss == 'max':
            m, _ = torch.max(output, 0)
            return m
        elif self.config.loss == 'spike_count':
            return torch.sum(output, 0)
        else:
            p = torch.softmax(output, dim=2)
            return torch.sum(p, dim=0)

    def calc_loss(self, output, y):

        if self.config.loss == 'mean': m = torch.mean(output, 0)
        elif self.config.loss == 'max': m, _ = torch.max(output, 0)
        elif self.config.loss == 'spike_count': m = torch.sum(output, 0)
        elif self.config.loss == 'sum':
            softmax_fn = nn.Softmax(dim=2)
            m = torch.sum(softmax_fn(output), 0)

        # probably better to add it in init, or in general do it one time only
        if self.config.loss_fn == 'CEloss':
            #compare using this to directly using nn.CrossEntropyLoss

            CEloss = nn.CrossEntropyLoss()
            loss = CEloss(m, y)
            #log_softmax_fn = nn.LogSoftmax(dim=1)
            #loss_fn = nn.NLLLoss()
            #log_p_y = log_softmax_fn(m)
            #loss = loss_fn(log_p_y, y)

            return loss



    def calc_metric(self, output, y):
        # mean accuracy over batch
        if self.config.loss == 'mean': m = torch.mean(output, 0)
        elif self.config.loss == 'max': m, _ = torch.max(output, 0)
        elif self.config.loss == 'spike_count': m = torch.sum(output, 0)
        elif self.config.loss == 'sum':
            softmax_fn = nn.Softmax(dim=2)
            m = torch.sum(softmax_fn(output), 0)

        return np.mean((torch.max(y,1)[1]==torch.max(m,1)[1]).detach().cpu().numpy())



    def fine_tune(self, train_loader, valid_loader, test_loader, device):

        #if self.config.spiking_neuron_type == 'plif' and self.config.spiking_neuron_type_finetuning == 'lif':

        self.config.DCLSversion = 'max'
        self.config.model_type = 'snn_delays_lr0'

        self.config.lr_w = self.config.lr_w_finetuning
        self.config.max_lr_w = self.config.max_lr_w_finetuning

        self.config.dropout_p = self.config.dropout_p_finetuning
        self.config.stateful_synapse_learnable = self.config.stateful_synapse_learnable_finetuning
        self.config.spiking_neuron_type = self.config.spiking_neuron_type_finetuning
        self.config.epochs = self.config.epochs_finetuning

        self.config.final_epoch = 0

        self.config.wandb_run_name = self.config.wandb_run_name_finetuning
        self.config.wandb_group_name = self.config.wandb_group_name_finetuning


        self.__init__(self.config)
        self.to(device)
        self.load_state_dict(torch.load(self.config.save_model_path), strict=False)

        for i in range(len(self.blocks)):
            self.blocks[i][0][0].SIG *= 0

            # if i < len(self.blocks) - 2:
            #     self.blocks[i][0][0].weight.requires_grad = False
            #     if self.config.use_batchnorm:
            #         self.blocks[i][0][1].weight.requires_grad = False
            #         self.blocks[i][0][1].bias.requires_grad = False

        self.round_pos()

        self.config.save_model_path = self.config.save_model_path_finetuning
        self.train_model(train_loader, valid_loader, test_loader, device)



    def train_model(self, train_loader, valid_loader, test_loader, device):

        #######################################################################################
        #           Main Training Loop for all models
        #
        #
        #
        ##################################    Initializations    #############################

        set_seed(self.config.seed)

        run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{self.config.model_type}_{self.config.dataset}_{run_timestamp}"
        run_dir = os.path.join("run", run_name)
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir
        print(f"[Run] Output directory: {run_dir}")

        if self.config.use_wandb:

            cfg = {k:v for k,v in dict(vars(Config)).items() if '__' not in k}

            wandb.login(key=self.config.wandb_token)

            wandb.init(
                project= self.config.wandb_project_name,
                name=self.config.wandb_run_name,
                config = cfg,
                group = self.config.wandb_group_name)


        optimizers = self.optimizers()
        schedulers = self.schedulers(optimizers)

        augmentations = Augs(self.config)

        ##################################    Train Loop    ##############################


        loss_epochs = {'train':[], 'valid':[] , 'test':[]}
        metric_epochs = {'train':[], 'valid':[], 'test':[]}
        best_metric_val = 0 #1e6
        best_metric_test = 0 #1e6
        best_loss_val = 1e6

        pre_pos_epoch = self.init_pos.copy()
        pre_pos_5epochs = self.init_pos.copy()
        batch_count = 0
        for epoch in range(self.config.epochs):
            self.adjust_noise_during_training(epoch, self.config.epochs)
            self.train()
            #last element in the tuple corresponds to the collate_fn return
            loss_batch, metric_batch = [], []
            pre_pos = pre_pos_epoch.copy()
            for i, (x, y, _) in enumerate(tqdm(train_loader)):
                # x for shd and ssc is: (batch, time, neurons)

                y = F.one_hot(y, self.config.n_outputs).float()

                if self.config.augment:
                    self._maybe_randomize_poisson_lam_train(device=x.device)
                    x, y = augmentations(x, y)

                x = x.permute(1,0,2).float().to(device)  #(time, batch, neurons)
                y = y.to(device)

                for opt in optimizers: opt.zero_grad()

                output = self.forward(x)
                loss = self.calc_loss(output, y)

                loss.backward()
                for opt in optimizers: opt.step()

                metric = self.calc_metric(output, y)

                loss_batch.append(loss.detach().cpu().item())
                metric_batch.append(metric)

                self.reset_model(train=True)

                if self.config.use_wandb and self.config.model_type == 'snn_delays':
                    wandb_pos_log = {}
                    for b in range(len(self.blocks)):
                        curr_pos = self.blocks[b][0][0].P.cpu().detach().numpy()
                        wandb_pos_log[f'dpos{b}'] = np.abs(curr_pos - pre_pos[b]).mean()
                        pre_pos[b] = curr_pos.copy()

                    wandb_pos_log.update({"batch":batch_count})
                    wandb.log(wandb_pos_log)
                    batch_count += 1


            if self.config.model_type == 'snn_delays':
                pos_logs = {}
                for b in range(len(self.blocks)):
                    pos_logs[f'dpos{b}_epoch'] = np.abs(pre_pos[b] - pre_pos_epoch[b]).mean()
                    pre_pos_epoch[b] = pre_pos[b].copy()

                if epoch%5==0 and epoch>0:
                    for b in range(len(self.blocks)):
                        pos_logs[f'dpos{b}_5epochs'] = np.abs(pre_pos[b] - pre_pos_5epochs[b]).mean()
                        pre_pos_5epochs[b] = pre_pos[b].copy()


            loss_epochs['train'].append(np.mean(loss_batch))
            metric_epochs['train'].append(np.mean(metric_batch))

            for scheduler in schedulers: scheduler.step()
            self.decrease_sig(epoch)



            ##################################    Eval Loop    #########################


            # Validation：可选择多尺度固定 lam 评估并平均
            if getattr(self.config, 'use_poisson_focus_selection', False) and hasattr(self.config, 'poisson_focus_lams'):
                v_loss_all, v_metric_all = [], []
                for clam in self.config.poisson_focus_lams:
                    cl, cm = self.eval_model_with_poisson(valid_loader, device, float(clam))
                    v_loss_all.append(cl)
                    v_metric_all.append(cm)
                loss_valid, metric_valid = float(np.mean(v_loss_all)), float(np.mean(v_metric_all))
            elif getattr(self.config, 'use_poisson_in_eval', False) and getattr(self.config, 'poisson_eval_lam', 0.0) > 0:
                loss_valid, metric_valid = self.eval_model_with_poisson(
                    valid_loader, device, float(self.config.poisson_eval_lam)
                )
            else:
                loss_valid, metric_valid = self.eval_model(valid_loader, device)

            loss_epochs['valid'].append(loss_valid)
            metric_epochs['valid'].append(metric_valid)

            if test_loader:
                if getattr(self.config, 'use_poisson_focus_selection', False) and hasattr(self.config, 'poisson_focus_lams'):
                    t_loss_all, t_metric_all = [], []
                    for clam in self.config.poisson_focus_lams:
                        tl, tm = self.eval_model_with_poisson(test_loader, device, float(clam))
                        t_loss_all.append(tl)
                        t_metric_all.append(tm)
                    loss_test, metric_test = float(np.mean(t_loss_all)), float(np.mean(t_metric_all))
                elif getattr(self.config, 'use_poisson_in_eval', False) and getattr(self.config, 'poisson_eval_lam', 0.0) > 0:
                    loss_test, metric_test = self.eval_model_with_poisson(
                        test_loader, device, float(self.config.poisson_eval_lam)
                    )
                else:
                    loss_test, metric_test = self.eval_model(test_loader, device)
            else:
                # could be improved
                loss_test, metric_test = 100, 0

            loss_epochs['test'].append(loss_test)
            metric_epochs['test'].append(metric_test)



            ########################## Logging and Plotting  ##########################

            print(f"=====> Epoch {epoch} : \nLoss Train = {loss_epochs['train'][-1]:.3f}  |  Acc Train = {100*metric_epochs['train'][-1]:.2f}%")
            print(f"Loss Valid = {loss_epochs['valid'][-1]:.3f}  |  Acc Valid = {100*metric_epochs['valid'][-1]:.2f}%  |  Best Acc Valid = {100*max(metric_epochs['valid'][-1], best_metric_val):.2f}%")

            if test_loader:
                print(f"Loss Test = {loss_epochs['test'][-1]:.3f}  |  Acc Test = {100*metric_epochs['test'][-1]:.2f}%  |  Best Acc Test = {100*max(metric_epochs['test'][-1], best_metric_test):.2f}%")


            if self.config.use_wandb:

                lr_w = schedulers[0].get_last_lr()[0] if self.config.scheduler_w != 'none' else self.config.lr_w
                lr_pos = schedulers[1].get_last_lr()[0] if self.config.model_type == 'snn_delays' and self.config.scheduler_pos != 'none' else self.config.lr_pos

                wandb_logs = {"Epoch":epoch,
                              "loss_train":loss_epochs['train'][-1],
                              "acc_train" : metric_epochs['train'][-1],
                              "loss_valid" : loss_epochs['valid'][-1],
                              "acc_valid" : metric_epochs['valid'][-1],
                              "loss_test" : loss_epochs['test'][-1],
                              "acc_test" : metric_epochs['test'][-1],
                              "poisson_train_lam": float(getattr(self.config, 'poisson_noise_lam', 0.0)),
                              "poisson_eval_lam": float(getattr(self.config, 'poisson_eval_lam', 0.0)),

                              "lr_w" : lr_w,
                              "lr_pos" : lr_pos}

                model_logs = self.get_model_wandb_logs()

                wandb_logs.update(model_logs)

                if self.config.model_type == 'snn_delays':
                    wandb_logs.update(pos_logs)

                wandb.log(wandb_logs)


            # ---- Save epoch metrics to JSON ----
            epoch_results = {
                'epoch': int(epoch),
                'loss_train': float(loss_epochs['train'][-1]),
                'acc_train': float(metric_epochs['train'][-1]),
                'loss_valid': float(loss_epochs['valid'][-1]),
                'acc_valid': float(metric_epochs['valid'][-1]),
                'loss_test': float(loss_epochs['test'][-1]) if test_loader else None,
                'acc_test': float(metric_epochs['test'][-1]) if test_loader else None,
                'best_acc_valid': float(best_metric_val),
                'best_loss_valid': float(best_loss_val),
                'poisson_train_lam': float(getattr(self.config, 'poisson_noise_lam', 0.0)),
                'poisson_eval_lam': float(getattr(self.config, 'poisson_eval_lam', 0.0)),
            }
            with open(os.path.join(run_dir, 'progress.json'), 'a') as f:
                f.write(json.dumps(epoch_results) + chr(10))

            if  metric_valid > best_metric_val:#  and (self.config.model_type != 'snn_delays' or epoch >= self.config.final_epoch - 1):
                print("# Saving best Metric model...")
                torch.save(self.state_dict(), os.path.join(run_dir, 'best_model_acc.pt'))
                best_metric_val = metric_valid
            
            if  loss_valid < best_loss_val:#  and (self.config.model_type != 'snn_delays' or epoch >= self.config.final_epoch - 1):
                print("# Saving best Loss model...")
                torch.save(self.state_dict(), os.path.join(run_dir, 'best_model_loss.pt'))
                best_loss_val = loss_valid
            
            if  metric_test > best_metric_test:#  and (self.config.model_type != 'snn_delays' or epoch >= self.config.final_epoch - 1):
                best_metric_test = metric_test


        self.plot_training_accuracy(
            metric_epochs, save_path=os.path.join(run_dir, "training_curve.png"),
            title_suffix=f"{self.config.model_type} | {self.config.dataset}"
        )

        torch.save(self.state_dict(), os.path.join(run_dir, "final_model.pt"))

        history = {
            "loss_train": [float(x) for x in loss_epochs["train"]],
            "acc_train": [float(x) for x in metric_epochs["train"]],
            "loss_valid": [float(x) for x in loss_epochs["valid"]],
            "acc_valid": [float(x) for x in metric_epochs["valid"]],
            "loss_test": [float(x) for x in loss_epochs["test"]],
            "acc_test": [float(x) for x in metric_epochs["test"]],
            "best_acc_valid": float(best_metric_val),
            "best_loss_valid": float(best_loss_val),
            "config": {k: str(v) for k, v in vars(self.config).items() if not k.startswith("__")},
        }
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

        if self.config.use_wandb:
            wandb.run.finish()


    def plot_training_accuracy(self, metric_epochs, save_path=None, title_suffix=''):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        epochs = list(range(1, len(metric_epochs['train']) + 1))
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, metric_epochs['train'], 'b-', linewidth=1.5, label='Train Acc')
        plt.plot(epochs, metric_epochs['valid'], 'g-', linewidth=1.5, label='Valid Acc')
        if metric_epochs['test'] and any(x > 0 for x in metric_epochs['test']):
            plt.plot(epochs, metric_epochs['test'], 'r-', linewidth=1.5, label='Test Acc')
        # Best Valid
        best_acc = max(metric_epochs['valid'])
        best_epoch = metric_epochs['valid'].index(best_acc) + 1
        plt.axhline(y=best_acc, color='orange', linestyle='--', linewidth=1, alpha=0.7)
        plt.plot(best_epoch, best_acc, 'rv', markersize=10, label=f'Best Valid: {best_acc:.4f} (Epoch {best_epoch})')
        plt.annotate(f'Best Valid: {best_acc:.4f}', xy=(best_epoch, best_acc),
            xytext=(best_epoch + len(epochs) * 0.02, best_acc + 0.04),
            fontsize=9, color='red', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='red', lw=1.2))
        # Best Test
        if metric_epochs['test'] and any(x > 0 for x in metric_epochs['test']):
            valid_test = [x for x in metric_epochs['test'] if x > 0]
            if valid_test:
                best_test = max(valid_test)
                best_test_epoch = metric_epochs['test'].index(best_test) + 1
                plt.axhline(y=best_test, color='purple', linestyle=':', linewidth=1, alpha=0.6)
                plt.plot(best_test_epoch, best_test, 'kD', markersize=8, label=f'Best Test: {best_test:.4f} (Epoch {best_test_epoch})')
                plt.annotate(f'Best Test: {best_test:.4f}', xy=(best_test_epoch, best_test),
                    xytext=(best_test_epoch + len(epochs) * 0.02, best_test - 0.06),
                    fontsize=9, color='purple', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='purple', lw=1.2))
        # Final annotations
        final_train = metric_epochs['train'][-1]
        final_valid = metric_epochs['valid'][-1]
        plt.annotate(f'Final Train: {final_train:.4f}',
            xy=(len(epochs), final_train),
            xytext=(len(epochs) * 0.55, final_train + 0.06),
            fontsize=8, color='blue')
        plt.annotate(f'Final Valid: {final_valid:.4f}',
            xy=(len(epochs), final_valid),
            xytext=(len(epochs) * 0.55, final_valid - 0.04),
            fontsize=8, color='green')
        if metric_epochs['test'] and any(x > 0 for x in metric_epochs['test']):
            final_test = metric_epochs['test'][-1]
            plt.annotate(f'Final Test: {final_test:.4f}',
                xy=(len(epochs), final_test),
                xytext=(len(epochs) * 0.55, final_test - 0.10),
                fontsize=8, color='red')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        newline = chr(10)
        plt.title('Training Accuracy Curves' + newline + title_suffix)
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f'[Plot] Training curve saved to {save_path}')
        plt.close()

    def eval_model(self, loader, device):
        # the creation of a temporary checkpoint 
        # should be removed as it can lead to errors
        torch.save(self.state_dict(), eventid + '.pt')
        self.eval()
        with torch.no_grad():

            if self.config.model_type != 'snn':
                for i in range(len(self.blocks)):
                    self.blocks[i][0][0].SIG *= 0
                    self.blocks[i][0][0].version = 'max'
                    self.blocks[i][0][0].DCK.version = 'max'
                self.round_pos()

            loss_batch, metric_batch = [], []
            for i, (x, y, _) in enumerate(tqdm(loader)):

                y = F.one_hot(y, self.config.n_outputs).float()

                x = x.permute(1,0,2).float().to(device)
                y = y.to(device)

                output = self.forward(x)

                loss = self.calc_loss(output, y)
                metric = self.calc_metric(output, y)

                loss_batch.append(loss.detach().cpu().item())
                metric_batch.append(metric)

                self.reset_model(train=False)

            if self.config.DCLSversion == 'gauss' and self.config.model_type != 'snn':
                for i in range(len(self.blocks)):
                    self.blocks[i][0][0].version = 'gauss'
                    self.blocks[i][0][0].DCK.version = 'gauss'

            self.load_state_dict(torch.load(eventid + '.pt'), strict=True)
            if os.path.exists(eventid + '.pt'):
                os.remove(eventid + '.pt')
            else:
                print(f"File '{eventid + '.pt'}' does not exist.")

        return np.mean(loss_batch), np.mean(metric_batch)
    def _maybe_randomize_poisson_lam_train(self, device=None):
        """训练时每 batch 从 [min, max] 均匀随机采样 Poisson λ"""
        mode = getattr(self.config, 'poisson_train_lam_mode', 'fixed')
        if mode != 'uniform':
            return

        lam_min = float(getattr(self.config, 'poisson_train_lam_min', 0.0))
        lam_max = float(getattr(self.config, 'poisson_train_lam_max', 1.0))
        if lam_max < lam_min:
            lam_min, lam_max = lam_max, lam_min

        if device is None:
            device = torch.device('cpu')

        lam = (lam_max - lam_min) * torch.rand((), device=device).item() + lam_min
        self.config.poisson_noise_lam = float(lam)

    def adjust_noise_during_training(self, epoch, total_epochs):
        """支持 linear/cosine/step 噪声调度"""
        if not hasattr(self.config, 'noise_schedule') or self.config.noise_schedule == 'constant':
            return

        progress = epoch / total_epochs

        if self.config.noise_schedule == 'linear':
            current_lam = (self.config.final_noise_lam - self.config.initial_noise_lam) * progress + self.config.initial_noise_lam
        elif self.config.noise_schedule == 'cosine':
            current_lam = self.config.final_noise_lam - 0.5 * (self.config.final_noise_lam - self.config.initial_noise_lam) * (1 + math.cos(math.pi * progress))
        elif self.config.noise_schedule == 'step' and epoch < self.config.noise_ramp_epochs:
            current_lam = self.config.initial_noise_lam + (self.config.final_noise_lam - self.config.initial_noise_lam) * (epoch / self.config.noise_ramp_epochs)
        else:
            return

        self.config.poisson_noise_lam = current_lam

    def eval_model_with_poisson(self, loader, device, lam: float):
        """Validation/Test with an explicit Poisson noise level (lam)."""
        torch.save(self.state_dict(), eventid + '.pt')
        self.eval()
        with torch.no_grad():
            if self.config.model_type != 'snn':
                for i in range(len(self.blocks)):
                    self.blocks[i][0][0].SIG *= 0
                    self.blocks[i][0][0].version = 'max'
                    self.blocks[i][0][0].DCK.version = 'max'
                self.round_pos()

            loss_batch, metric_batch = [], []
            for i, (x, y, _) in enumerate(tqdm(loader)):
                y_onehot = F.one_hot(y, self.config.n_outputs).float()
                x, _ = self._apply_poisson_noise_eval(x, y_onehot, float(lam), device=x.device)
                if x.dim() == 3:
                    x = x.permute(1, 0, 2).float().to(device)
                else:
                    x = x.float().to(device)

                y_onehot = y_onehot.to(device)
                output = self.forward(x)
                loss = self.calc_loss(output, y_onehot)
                metric = self.calc_metric(output, y_onehot)
                loss_batch.append(loss.detach().cpu().item())
                metric_batch.append(metric)
                self.reset_model(train=False)

            if self.config.DCLSversion == 'gauss' and self.config.model_type != 'snn':
                for i in range(len(self.blocks)):
                    self.blocks[i][0][0].version = 'gauss'
                    self.blocks[i][0][0].DCK.version = 'gauss'

            self.load_state_dict(torch.load(eventid + '.pt'), strict=True)
            if os.path.exists(eventid + '.pt'):
                os.remove(eventid + '.pt')

        return np.mean(loss_batch), np.mean(metric_batch)

    def plot_noise_robustness_curve(self, results, save_path=None, show=True, close=False):
        import matplotlib.pyplot as plt
        lam_values = sorted(results.keys())
        acc_values = [results[l] for l in lam_values]
        plt.figure(figsize=(8, 5))
        plt.plot(lam_values, acc_values, "o-", linewidth=2, markersize=6)
        plt.xlabel("Poisson Noise lambda")
        plt.ylabel("Accuracy")
        plt.title("Noise Robustness")
        plt.grid(True, alpha=0.3)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        if close:
            plt.close()

    def test_noise_robustness(self, test_loader, device, noise_levels=None):
  
      if noise_levels is None:
        noise_levels = [0, 0.05, 0.1, 0.15, 0.2, 0.3]
        
      results = {}
      original_state = self.training
      self.eval()
    
    
      original_lam = getattr(self.config, 'poisson_noise_lam', 0)
      original_augment = getattr(self.config, 'augment', False)
    
      with torch.no_grad():
        for lam in noise_levels:
         
            self.config.poisson_noise_lam = lam
            self.config.augment = True
            
            total_correct = 0
            total_samples = 0
            
            for x, y, _ in test_loader:
                y_onehot = F.one_hot(y, self.config.n_outputs).float()
                x, _ = self._apply_poisson_noise_eval(x, y_onehot, lam, device=x.device)
                if x.dim() == 3:
                    x = x.permute(1, 0, 2)

                x = x.float().to(device)
                y = y.to(device)
                
                output = self.forward(x)
                m = self.aggregate_output(output)
                pred = torch.argmax(m, dim=1)
                correct = (pred == y).sum().item()
                
                total_correct += correct
                total_samples += y.size(0)
                
                self.reset_model(train=False)
            
            accuracy = total_correct / total_samples
            results[lam] = accuracy
            print(f"zaoshengqiangdu lanb={lam}: accuracy = {accuracy:.4f}")
    
      self.config.poisson_noise_lam = original_lam
      self.config.augment = original_augment
      self.train(original_state)
    
      return results

    def _apply_poisson_noise_eval(self, x, y_onehot, lam, device=None):
        from augmentations import PoissonNoise, AdaptivePoissonNoise
        if device is not None:
            x = x.to(device)
            y_onehot = y_onehot.to(device)
        if lam <= 0:
            return x, y_onehot
        if getattr(self.config, 'poisson_noise_adaptive', False):
            return AdaptivePoissonNoise(
                base_lam=float(lam),
                adaptation_factor=getattr(self.config, 'poisson_adaptation_factor', 0.5),
                apply_to=getattr(self.config, 'poisson_apply_to', 'spikes'),
            )(x, y_onehot)
        return PoissonNoise(
            lam=float(lam),
            apply_to=getattr(self.config, 'poisson_apply_to', 'spikes'),
        )(x, y_onehot)

