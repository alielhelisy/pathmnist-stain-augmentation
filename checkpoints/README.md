# Checkpoints

`E1_seed42.pt` in this folder is the **validation-selected checkpoint** used for the demo (configuration E1:
ImageNet-pretrained ResNet18, new 512 → 9 layer, all layers fine-tuned; best epoch 13, validation macro-F1 0.9960).
All twelve checkpoints are in the public Google Drive folder
https://drive.google.com/drive/folders/1Z_efGvaxJH1I33H1ZwsWnGJNSDCVV82H (subfolder `checkpoints`).
The final notebook downloads them automatically when `TRAIN = False`.

Each file is a `torch.save` dictionary: `state` (state_dict), `config`, `seed`, `best_epoch`, `val_macro_f1`, `history`.
Reload (same preprocessing as the test pipeline: RGB 64×64, scale to [0, 1], ImageNet mean/std):

```python
import torch
from torchvision.models import resnet18
meta = torch.load('checkpoints/E1_seed42.pt', map_location='cpu')
net = resnet18(); net.fc = torch.nn.Linear(512, 9)
net.load_state_dict(meta['state']); net.eval()
```

| Run | Size (bytes) | SHA-256 | Google Drive file ID |
|---|---|---|---|
| B0_seed7 | 1,175,399 | `013596ea8d4eb377…` | `1qAl_n_aZK28VAkIoFedTD1YhyNctcpg7` |
| B0_seed42 | 1,175,449 | `31cd21ff09f22b63…` | `1tosn7Jpt4nm3_bA_q4eu72BUlSCYMHzd` |
| B0_seed2026 | 1,175,549 | `8fb1967013ffdc44…` | `1LOpKc8G-K1x64Co3_ndkGbZbtyVio1er` |
| E1_seed7 | 44,802,059 | `a45b74fc125cb699…` | `185tI7qlJnL_s4J-HpFQWUELdjkKH_Y5E` |
| E1_seed42 | 44,802,187 | `6533a00dac044e6e…` | `1zSm7_UjrHWyfRWE7Y-jjf-dNebVeKtTD` |
| E1_seed2026 | 44,802,443 | `578a9fe9b5a8718d…` | `1UEwKoUf7gYT4ktA7buAtEHCd56e4dAMb` |
| E2_seed7 | 44,802,059 | `323cf3e71abd6084…` | `1eOU3ldadW3Mazn-UfcKJ-wMSRFWpzLC3` |
| E2_seed42 | 44,802,187 | `b4b4a1a2c143a7bc…` | `1_HWDZVVQKBK3f3ngjl6QoPnfBYbkr0mT` |
| E2_seed2026 | 44,802,443 | `e0f0b37db147eb45…` | `1RvQ_kcmDU9IeH6sqb2S6MhH5fgNtAhEv` |
| E3_seed7 | 44,802,059 | `e94f50637cc7533b…` | `1BTUMwus6L3UpVHtO2OvRnJr9tf6FFduP` |
| E3_seed42 | 44,802,187 | `39fcfaa179e616f2…` | `1Yb_UIYiKIXcis1LhQcKvhsugGJNfX24m` |
| E3_seed2026 | 44,802,443 | `5e5b5d687ad28fde…` | `1fKVW5a10P5IjPXmZRa4ZoMaTPr2XipYs` |
