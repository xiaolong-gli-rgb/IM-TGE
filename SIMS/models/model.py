import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg
from models.Audio_encoder import AudioEncoder
from models.Vision_encoder import VisionEncoder
from models.Text_encoder import TextEncoder
from models.trans.transformer import TransformerEncoder
from models.classifier import BaseClassifier


def check_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


class TVA_fusion(nn.Module):
    def __init__(self, config=cfg):
        super().__init__()
        self.config = config
        self.text_dropout = config.SIMS.downStream.text_drop_out
        self.encoder_fea_dim = config.SIMS.downStream.encoder_fea_dim
        
        self.audio_encoder = AudioEncoder(config)
        self.video_encoder = VisionEncoder(config)
        self.text_encoder = TextEncoder(config=config)

        self.text_proj = nn.Linear(self.encoder_fea_dim, self.encoder_fea_dim)
        self.video_proj = nn.Linear(self.encoder_fea_dim, self.encoder_fea_dim)
        self.audio_proj = nn.Linear(self.encoder_fea_dim, self.encoder_fea_dim)

        self.vision_with_text = TransformerEncoder(
            embed_dim=self.encoder_fea_dim,
            num_heads=config.SIMS.downStream.vision_text_nhead,
            layers=config.SIMS.downStream.vision_text_tf_num_layers,
            attn_dropout=config.SIMS.downStream.drop_out,
            relu_dropout=config.SIMS.downStream.drop_out,
            res_dropout=config.SIMS.downStream.drop_out,
            embed_dropout=config.SIMS.downStream.drop_out,
            attn_mask=config.SIMS.downStream.attn_mask
        )
        self.audio_with_text = TransformerEncoder(
            embed_dim=self.encoder_fea_dim,
            num_heads=config.SIMS.downStream.audio_text_nhead,
            layers=config.SIMS.downStream.audio_text_tf_num_layers,
            attn_dropout=config.SIMS.downStream.drop_out,
            relu_dropout=config.SIMS.downStream.drop_out,
            res_dropout=config.SIMS.downStream.drop_out,
            embed_dropout=config.SIMS.downStream.drop_out,
            attn_mask=config.SIMS.downStream.attn_mask
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(self.encoder_fea_dim * 3, self.encoder_fea_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.encoder_fea_dim, 1)
        )

        self.device = config.DEVICE
        self.model_path = config.SIMS.path.model_path + str(config.seed) + '/'
        check_dir(self.model_path)

    def load_froze(self):
        model_path = self.config.SIMS.path.encoder_path + str(self.config.seed) + '/'
        self.audio_encoder.load_state_dict(
            torch.load(model_path + 'best_loss_audio_encoder.pt', map_location=self.device))
        self.video_encoder.load_state_dict(
            torch.load(model_path + 'best_loss_vision_encoder.pt', map_location=self.device))
        
        for param in self.audio_encoder.parameters():
            param.requires_grad = False
        for param in self.video_encoder.parameters():
            param.requires_grad = False

    def forward(self, sample1, sample2=None, mode='train'):

        device = self.device

        last_hidden_text, pooler_text = self.text_encoder(sample1['raw_text'], device=device)
        text_seq = last_hidden_text
        text_seq = F.dropout(text_seq, p=self.text_dropout, training=self.training)          
        
        video_seq, video_pooled = self.video_encoder(
            sample1['vision'].to(device).float(),
            key_padding_mask=sample1['vision_padding_mask'].to(device),
            return_sequence=True          
        )  


        audio_seq, audio_pooled = self.audio_encoder(
            sample1['audio'].to(device).float(),
            key_padding_mask=sample1['audio_padding_mask'].to(device),
            return_sequence=True
        )   

        video_seq = self.video_proj(video_seq)        
        audio_seq = self.audio_proj(audio_seq)        
        text_emb = self.text_proj(pooler_text)       

        text_seq_t = text_seq.permute(1, 0, 2)        
        video_seq_t = video_seq.permute(1, 0, 2)     
        audio_seq_t = audio_seq.permute(1, 0, 2)     

        h_v = self.vision_with_text(
            text_seq_t,
            video_seq_t,
            video_seq_t
        ) 
        v_enhanced = h_v[0]   

        # 音频同理
        h_a = self.audio_with_text(
            text_seq_t,
            audio_seq_t,
            audio_seq_t
        )
        a_enhanced = h_a[0]

        fused = torch.cat([text_emb, v_enhanced, a_enhanced], dim=-1) 
        pred = self.fusion_mlp(fused).squeeze(-1)

        if mode == 'train':
            labels = sample1['labels']['M'].to(device).float().squeeze()
            loss = nn.MSELoss()(pred, labels)
            return pred, loss, None, loss, None
        else:
            return pred, None

    def save_model(self, name=None):
        mode_path = self.model_path + ('TVA_fusion' if name is None else name) + '_model.pt'
        torch.save(self.state_dict(), mode_path)
        print(f"Model saved to {mode_path}")

    def load_model(self, name=None):
        mode_path = self.model_path + ('TVA_fusion' if name is None else name) + '_model.pt'
        self.load_state_dict(torch.load(mode_path, map_location=self.device))
        print(f"Model loaded from {mode_path}")
