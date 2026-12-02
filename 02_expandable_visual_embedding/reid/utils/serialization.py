import os.path as osp

import torch


def load_checkpoint(path):
    if not osp.isfile(path):
        raise FileNotFoundError("No checkpoint found at '{}'".format(path))
    checkpoint = torch.load(path, map_location='cpu')
    print("=> Loaded checkpoint '{}'".format(path))
    return checkpoint
