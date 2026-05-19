from transformers import BertModel, BertTokenizer
from torch import nn
from models.classifier import BaseClassifier
import torch
import os
import SIMS.config as cfg


def check_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

class TextEncoder(nn.Module):

    def __init__(self, config=cfg, name=None):
        super(TextEncoder, self).__init__()
        self.name = name
        language = config.SIMS.downStream.language
        if language == 'en':
            self.tokenizer = BertTokenizer.from_pretrained('/home/sharing/disk1/models/bert-base-uncased')
            self.extractor = BertModel.from_pretrained('/home/sharing/disk1/models/bert-base-uncased')
        elif language == 'cn':
            self.tokenizer = BertTokenizer.from_pretrained('/home/sharing/disk1/models/bert-base-chinese')
            self.extractor = BertModel.from_pretrained('/home/sharing/disk1/models/bert-base-chinese')
            
    def forward(self, text, device=None):
        if device is None:
            device = self.device
        x = self.tokenizer(text, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        x = self.extractor(**x)
        last_hidden_state = x['last_hidden_state']
        pooler_output = x['pooler_output']
        return last_hidden_state, pooler_output

class TextPretrain(nn.Module):
    def __init__(self, config=cfg, encoder_fea_dim=None):
        super(TextPretrain, self).__init__()
        if encoder_fea_dim is None:
            encoder_fea_dim = config.SIMS.downStream.encoder_fea_dim
        self.encoder = TextEncoder(config)
        self.classifier = BaseClassifier(
            input_size=encoder_fea_dim,
            hidden_size=[int(encoder_fea_dim / 2), int(encoder_fea_dim / 8)],
            output_size=1, name='TextClassifier',
        )
        self.device = config.DEVICE
        self.criterion = torch.nn.MSELoss()
        self.config = config
        self.model_path = config.SIMS.path.encoder_path + str(config.seed) + '/'
        check_dir(self.model_path)

    def forward(self, text, label, return_loss=True, device=None):
        if device is None:
            device = self.device
        _, pooler = self.encoder(text, device=device)  
        pred = self.classifier(pooler).squeeze()

        if return_loss:
            loss = self.criterion(pred.squeeze(), label.squeeze())
            return pred, loss
        else:
            return pred

    def save_model(self, name='best_loss'):
        # save all modules
        encoder_path = self.model_path + name + '_text_encoder.pt'
        decoder_path = self.model_path + name + '_text_decoder.pt'
        torch.save(self.encoder.state_dict(), encoder_path)
        torch.save(self.classifier.state_dict(), decoder_path)
        print('model saved at:', encoder_path, decoder_path)

    def load_model(self, name='best_loss', module=None):
        encoder_path = self.model_path + name + '_text_encoder.pt'
        decoder_path = self.model_path + name + '_text_decoder.pt'
        print('model loaded from:')

        if module == 'encoder' or module == 'all' or module is None:
            self.encoder.load_state_dict(torch.load(encoder_path, map_location=self.device))
            print(encoder_path)
        if module == 'decoder' or module == 'all' or module is None:
            self.classifier.load_state_dict(torch.load(decoder_path, map_location=self.device))
            print(decoder_path)


def main():
    # 配置
    config = cfg
    config.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.SIMS.downStream.language = 'en' 
    config.SIMS.downStream.text_fea_dim = 768  
    config.SIMS.downStream.proj_fea_dim = 256  

    text_encoder = TextEncoder(config=config).to(config.DEVICE)

    sample_texts = [
        "This is a sample text for testing.",
        "Another example to check the output shapes.",
        "Testing the TextEncoder with multiple sentences."
    ]

    # 测试输出
    with torch.no_grad():
        last_hidden_state, pooler_output = text_encoder(sample_texts)
        print("Last Hidden State Shape:", last_hidden_state.shape)
        print("Pooler Output Shape:", pooler_output.shape)


if __name__ == "__main__":
    main()


