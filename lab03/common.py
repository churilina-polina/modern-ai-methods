"""Общие настройки лабораторной работы 3: пути, устройство, фиксация seed."""
import os
import random
import warnings

import certifi
import numpy as np
import torch

os.environ.setdefault('SSL_CERT_FILE', certifi.where())
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CKPT_DIR = os.path.join(BASE_DIR, 'checkpoints')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
for d in (DATA_DIR, CKPT_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)

EOS = '<|endoftext|>'
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
