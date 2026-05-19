import torch
import os

seed = 3333
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
root_path = os.path.dirname(__file__)

LOGPATH = os.path.join(root_path, 'log/')

if not os.path.exists(LOGPATH):
    os.makedirs(LOGPATH)

class MOSEI:
    class path:
        raw_data_path = '/home/sharing/disk1/lisongze_xiaolong/xiaolong/XL/FeaDA-main_re/MOSEI/data/unaligned_50.pkl'   # 修改为实际路径
        model_path = os.path.join(root_path, './save_models/all_model/MOSEI/')
        encoder_path = os.path.join(root_path, './save_models/uni_fea_encoder/MOSEI/')
        cache_dir = '/home/sharing/disk1/lisongze_xiaolong/xiaolong/XL/FeaDA-main_re/MOSEI/cache/MOSEI/'  # 添加缓存目录

    class downStream:
        language = 'en'

        encoder_fea_dim = 768

        text_fea_dim = 768

        vision_fea_dim = 35
        vision_seq_len = 500
        proj_fea_dim = 256
        audio_fea_dim = 74#74
        audio_seq_len =500#500

        vision_drop_out, audio_drop_out = 0.5, 0.5
        vision_nhead, audio_nhead = 8, 8
        vision_dim_feedforward = encoder_fea_dim
        audio_dim_feedforward = encoder_fea_dim
        vision_tf_num_layers, audio_tf_num_layers = 2, 5
        vision_attn_mask, audio_attn_mask = False, False

        audio_text_nhead, vision_text_nhead = 8, 8
        vision_text_tf_num_layers, audio_text_tf_num_layers = 2, 2

        drop_out = 0.05
        text_drop_out = 0.3
        attn_mask = True

        batch_size = 32#8
        update_epochs = 4

        class visionPretrain:
            lr = 1e-4
            epoch = 30
            decay = 1e-3

        class audioPretrain:
            lr = 1e-4
            epoch = 30
            decay = 1e-3

        class TVAtrain:
            text_lr = 1e-5
            audio_lr = 1e-3
            vision_lr = 1e-4#3
            other_lr = 1e-4
            text_decay = 1e-2
            audio_decay = 1e-3
            vision_decay = 1e-3
            other_decay = 1e-2
            epoch = 15


