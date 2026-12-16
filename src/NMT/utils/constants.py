import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PAD_TOKEN_ID = 0
EOS_TOKEN_ID = 1
LABEL_PAD_TOKEN_ID = -100
