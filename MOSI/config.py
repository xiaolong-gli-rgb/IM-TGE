import torch
import os

seed = 3333
DEVICE = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

root_path = os.path.dirname(__file__)
LOGPATH = os.path.join(root_path, 'log/')
if not os.path.exists(LOGPATH):
    os.makedirs(LOGPATH)

class MOSI:
    class path:
        raw_data_path = '/home/sharing/disk1/IM-TGE/MOSI/data/unaligned_50.pkl'  
        model_path = os.path.join(root_path, './save_models/all_model/MOSI/')
        encoder_path = os.path.join(root_path, './save_models/uni_fea_encoder/MOSI/')

    class downStream:
        language = 'en'
        encoder_fea_dim = 768
        text_fea_dim = 768
        vision_fea_dim = 20
        audio_fea_dim = 5
        vision_seq_len = 500
        audio_seq_len = 375
        vision_nhead = 8
        audio_nhead = 8
        vision_tf_num_layers = 2
        audio_tf_num_layers = 2
        vision_drop_out = 0.5
        audio_drop_out = 0.5
        vision_attn_mask = False
        audio_attn_mask = False

        vision_text_nhead = 8
        audio_text_nhead = 8
        vision_text_tf_num_layers = 2
        audio_text_tf_num_layers = 2
        drop_out = 0.1
        text_drop_out = 0
        attn_mask = False

        batch_size = 24
        update_epochs = 1

        class visionPretrain:
            lr = 1e-3
            epoch = 50
            decay = 1e-3

        class audioPretrain:
            lr = 1e-3
            epoch = 50
            decay = 1e-3

        class TVAtrain:
            text_lr = 5e-5
            audio_lr = 1e-3
            vision_lr = 1e-3
            other_lr = 1e-3
            text_decay = 1e-3
            audio_decay = 1e-3
            vision_decay = 1e-3
            other_decay = 1e-3
            epoch = 30