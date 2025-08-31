import torch
import torch.nn as nn
import torchvision.models as models

class ResNetLSTM(nn.Module):
    def __init__(self, hidden_size=256, num_classes=2):
        super(ResNetLSTM, self).__init__()
        resnet = models.resnet50(pretrained=True)
        modules = list(resnet.children())[:-1]  # remove final fc
        self.resnet = nn.Sequential(*modules)
        self.lstm = nn.LSTM(2048, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):  # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        cnn_embed_seq = []
        for t in range(T):
            with torch.no_grad():
                feat = self.resnet(x[:, t, :, :, :])
            feat = feat.view(B, -1)
            cnn_embed_seq.append(feat)
        cnn_embed_seq = torch.stack(cnn_embed_seq, dim=1)
        lstm_out, _ = self.lstm(cnn_embed_seq)
        lstm_last_out = lstm_out[:, -1, :]
        out = self.fc(lstm_last_out)
        return out
