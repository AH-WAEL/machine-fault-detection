import os, re, sys, time
import numpy as np
import librosa
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        self.conv1    = nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False)
        self.bn1      = nn.BatchNorm2d(out_ch)
        self.conv2    = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2      = nn.BatchNorm2d(out_ch)
        self.pool     = nn.MaxPool2d(2, 2) if pool else nn.Identity()
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch else nn.Identity()
        )
    def forward(self, x):
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.pool(F.relu(out + residual))


class MachineAudioCNN(nn.Module):
    def __init__(self, num_classes=6, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3,   32),
            ConvBlock(32,  64),
            ConvBlock(64,  128),
            ConvBlock(128, 256),
            ConvBlock(256, 512),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.gap(self.features(x)))


SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(SCRIPT_DIR, "best_cnn_model.pt")
CONFIG_PATH = os.path.join(SCRIPT_DIR, "model_config.pkl")

cfg    = joblib.load(CONFIG_PATH)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MachineAudioCNN(num_classes=cfg["num_classes"]).to(DEVICE)
ckpt  = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()



def read_audio(path):
    y, _ = librosa.load(path, sr=cfg["sr"], mono=True, res_type="soxr_hq")
    return y



def preprocess_and_predict(y, img_size):
    rms = np.sqrt(np.mean(y ** 2))
    if rms > 0:
        y = y / rms * 0.1

    tl = cfg["target_len"]
    y  = np.pad(y, (0, max(0, tl - len(y))))[:tl].astype(np.float32)

    mel    = librosa.feature.melspectrogram(
        y=y, sr=cfg["sr"], n_mels=cfg["n_mels"],
        n_fft=cfg["n_fft"], hop_length=cfg["hop_length"]
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    delta     = librosa.feature.delta(mel_db)
    delta2     = librosa.feature.delta(mel_db, order=2)
    spec   = np.stack([mel_db, delta, delta2], axis=0).astype(np.float32)

    for i in range(3):
        mn, mx = spec[i].min(), spec[i].max()
        spec[i] = (spec[i] - mn) / (mx - mn + 1e-8)


    tensor = torch.from_numpy(spec).unsqueeze(0)
    tensor = F.interpolate(
        tensor, size=(img_size, img_size),
        mode="bilinear", align_corners=False
    ).to(DEVICE)

    # Model inference
    with torch.no_grad():
        pred = model(tensor).argmax(dim=1).item()

    return pred


data_dir  = sys.argv[1]
wav_files = sorted(
    [f for f in os.listdir(data_dir) if f.endswith(".wav")],
    key=lambda f: int(re.sub(r"\D", "", f) or 0)
)

#verify correct numeric order

for fname in wav_files:
    print(fname)


predictions = []
times       = []
img_size    = cfg["img_size"]

for fname in wav_files:
    fpath = os.path.join(data_dir, fname)


    y = read_audio(fpath)

    t_start = time.time()

    pred = preprocess_and_predict(y, img_size)

    elapsed = time.time() - t_start

    predictions.append(int(pred))
    times.append(elapsed)


# ── Write results.txt ─────────────────────────────────────────────────
with open("results.txt", "w") as f:
    f.write("\n".join(str(p) for p in predictions) + "\n")

# ── Write time.txt ────────────────────────────────────────────────────
with open("time.txt", "w") as f:
    f.write("\n".join(f"{t:.3f}" for t in times) + "\n")

print(f"Done. {len(predictions)} files processed.")