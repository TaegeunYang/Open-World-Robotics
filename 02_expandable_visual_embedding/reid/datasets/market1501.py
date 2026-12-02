import glob
import os.path as osp
import re

from ..utils.data import BaseImageDataset


class Market1501(BaseImageDataset):
    dataset_dir = 'Market-1501-v15.09.15'

    def __init__(self, root, verbose=True):
        dataset_dir = osp.join(root, self.dataset_dir)
        self.query = self._process_dir(osp.join(dataset_dir, 'query'))
        self.gallery = self._process_dir(osp.join(dataset_dir, 'bounding_box_test'))
        if verbose:
            print("=> Market1501 loaded")
            print("  Query images: {}".format(len(self.query)))
            print("  Gallery images: {}".format(len(self.gallery)))

    @staticmethod
    def _process_dir(path):
        if not osp.isdir(path):
            raise RuntimeError("'{}' is not available".format(path))
        pattern = re.compile(r'(-?\d+)_c(\d)')
        dataset = []
        for image in glob.glob(osp.join(path, '*.jpg')):
            match = pattern.match(osp.basename(image))
            if match is None:
                raise ValueError("Invalid Market-1501 filename: {}".format(image))
            pid, camera = map(int, match.groups())
            if pid == -1:
                continue
            if not (0 <= pid <= 1501 and 1 <= camera <= 6):
                raise ValueError("Invalid Market-1501 ID or camera: {}".format(image))
            dataset.append((image, pid, camera - 1))
        if not dataset:
            raise RuntimeError("No Market-1501 images found in '{}'".format(path))
        return dataset
