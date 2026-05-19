import torch
import torch.nn as nn
from tqdm import tqdm
import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg
from data_loader import MOSEIDataloader
from models.model import TVA_fusion
from utils import write_log, set_random_seed, write_config, Metrics

def train_epoch(model, dataloader, optimizer, criterion, device, update_epochs):
    model.train()
    total_loss = 0.0
    num_samples = 0
    optimizer.zero_grad()
    steps = 0   

    for batch in dataloader:
        for k in batch:
            if isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(device)
        batch['labels']['M'] = batch['labels']['M'].to(device)

        pred, loss, _, _, _ = model(batch, mode='train')
        loss.backward()
        steps += 1

        if steps % update_epochs == 0:
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * len(batch['labels']['M'])
        num_samples += len(batch['labels']['M'])


    if steps % update_epochs != 0:
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / num_samples

def eval_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)
            # 显式移动 labels
            batch['labels']['M'] = batch['labels']['M'].to(device)

            pred, _ = model(batch, mode='test')
            labels = batch['labels']['M'].float().squeeze()
            loss = criterion(pred, labels)
            total_loss += loss.item() * len(labels)
            all_preds.append(pred.cpu())
            all_labels.append(labels.cpu())
    avg_loss = total_loss / len(dataloader.dataset)
    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    metrics = Metrics().eval_mosei_regression(torch.tensor(labels), torch.tensor(preds))
    return avg_loss, metrics

def TVA_train_fusion(config, metrics, seed, train_data, valid_data, layer_tag=""):
    print('---------------TVA_EXP---------------')
    print(f'--(Layer: {layer_tag})--------------')

    set_random_seed(seed)
    device = config.DEVICE
    log_path = config.LOGPATH + f"TVA_train_seed{seed}_" + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.log'
    write_config(config, log_path)    

    update_epochs = config.MOSEI.downStream.update_epochs

    model = TVA_fusion(config).to(device)
    
    model.load_froze()

    text_lr = config.MOSEI.downStream.TVAtrain.text_lr
    audio_lr = config.MOSEI.downStream.TVAtrain.audio_lr
    vision_lr = config.MOSEI.downStream.TVAtrain.vision_lr
    other_lr = config.MOSEI.downStream.TVAtrain.other_lr

    text_decay = config.MOSEI.downStream.TVAtrain.text_decay
    audio_decay = config.MOSEI.downStream.TVAtrain.audio_decay
    vision_decay = config.MOSEI.downStream.TVAtrain.vision_decay
    other_decay = config.MOSEI.downStream.TVAtrain.other_decay
    


    text_params = list(model.text_encoder.parameters()) + list(model.text_proj.parameters())

    audio_params = list(model.audio_proj.parameters()) + list(model.audio_with_text.parameters())

    vision_params = list(model.video_proj.parameters()) + list(model.vision_with_text.parameters())

    other_params = list(model.fusion_mlp.parameters())

    optimizer_grouped_parameters = [
        {'params': text_params, 'weight_decay': text_decay, 'lr': text_lr},
        {'params': audio_params, 'weight_decay': audio_decay, 'lr': audio_lr},
        {'params': vision_params, 'weight_decay': vision_decay, 'lr': vision_lr},
        {'params': other_params, 'weight_decay': other_decay, 'lr': other_lr}
    ]
    optimizer = torch.optim.Adam(optimizer_grouped_parameters)

    criterion = nn.L1Loss()

    best_mae = float('inf')
    for epoch in range(1, config.MOSEI.downStream.TVAtrain.epoch + 1):
        train_loss = train_epoch(model, train_data, optimizer, criterion, device, update_epochs)
        valid_loss, valid_metrics = eval_epoch(model, valid_data, criterion, device)
        print(f"Seed {seed} | Epoch {epoch}: Train Loss={train_loss:.4f}, Valid Loss={valid_loss:.4f}, "
              f"MAE={valid_metrics['MAE']:.4f}, Corr={valid_metrics['Corr']:.4f}")



        if valid_metrics['MAE'] < best_mae:
            best_mae = valid_metrics['MAE']

            model.save_model(name=f'best_seed{seed}{ablation_tag}_{layer_tag}')

    print(f"Training finished. Best valid MAE: {best_mae:.4f}")
    return best_mae

def TVA_test_fusion(config, metrics, test_data):
    seed = config.seed
    log_path = config.LOGPATH + f"TVA_test_seed{seed}_" + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.log'

    write_config(config, log_path)
    model = TVA_fusion(config).to(config.DEVICE)
    model.load_model(name=f'best_seed{seed}')
    criterion = nn.L1Loss()
    test_loss, test_metrics = eval_epoch(model, test_data, criterion, config.DEVICE)

    log = '\nTVA_Test result\n\tHas0_acc_2:%s\n\tHas0_F1_score:%s\n\tNon0_acc_2:%s\n\t' \
          'Non0_F1_score:%s\n\tMult_acc_5:%s\n\tMult_acc_7:%s\n\tMAE:%s\n\tCorr:%s\n\tLoss:%s\n' \
          '------------------------------------------' % (
              test_metrics['Has0_acc_2'], test_metrics['Has0_F1_score'],
              test_metrics['Non0_acc_2'], test_metrics['Non0_F1_score'],
              test_metrics['Mult_acc_5'], test_metrics['Mult_acc_7'],
              test_metrics['MAE'], test_metrics['Corr'], test_loss
          )
    print(log)
    write_log(log, log_path)
    return test_metrics