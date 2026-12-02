from __future__ import print_function, absolute_import
import time
import collections
from collections import OrderedDict
import numpy as np
import torch
import random
import copy

from .evaluation_metrics import cmc, mean_ap, top1_match
from .utils.meters import AverageMeter
from .utils.rerank import re_ranking
from .utils import to_torch

from tqdm import tqdm


def extract_features_with_progress(model, data_loader, print_freq=50):
    model.eval()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    features = OrderedDict()
    labels = OrderedDict()

    end = time.time()

    with torch.no_grad():
        progress_bar = tqdm(enumerate(data_loader), total=len(data_loader), desc='Extract Features')

        for i, (imgs, fnames, pids, _) in progress_bar:
            data_time.update(time.time() - end)

            outputs = extract_cnn_feature(model, imgs)
            for fname, output, pid in zip(fnames, outputs, pids):
                features[fname] = output
                labels[fname] = pid

            batch_time.update(time.time() - end)
            end = time.time()


            # if (i + 1) % print_freq == 0:   
            progress_bar.set_postfix({
                # 'Time': '{:.3f} ({:.3f})'.format(batch_time.val, batch_time.avg),
                # 'Data': '{:.3f} ({:.3f})'.format(data_time.val, data_time.avg),
                'Batch_size': outputs.shape[0],
                'Feature_shape': str(outputs.shape) 
            })

    return features, labels
def extract_cnn_feature(model, inputs):
    inputs = to_torch(inputs).cuda()
    outputs = model(inputs)
    outputs = outputs.data.cpu()
    return outputs

def extract_features(model, data_loader, print_freq=50):
    model.eval()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    features = OrderedDict()
    labels = OrderedDict()

    end = time.time()
    with torch.no_grad():
        for i, (imgs, fnames, pids, _) in enumerate(data_loader):
            data_time.update(time.time() - end)

            outputs = extract_cnn_feature(model, imgs)
            for fname, output, pid in zip(fnames, outputs, pids):
                features[fname] = output
                labels[fname] = pid

            batch_time.update(time.time() - end)
            end = time.time()

            if (i + 1) % print_freq == 0:
                print('Extract Features: [{}/{}]\t'
                      'Time {:.3f} ({:.3f})\t'
                      'Data {:.3f} ({:.3f})\t'
                      .format(i + 1, len(data_loader),
                              batch_time.val, batch_time.avg,
                              data_time.val, data_time.avg))

    return features, labels

def extract_all_features(model, dataloader):
    model.eval()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    with torch.no_grad():
        fg = torch.FloatTensor()
        fp = torch.FloatTensor()
        time.sleep(2)
        end = time.time()
        for i, (inputs, _, _, _) in enumerate(dataloader):
            data_time.update(time.time() - end)
            g, p = model.module.extract_all_features(inputs.cuda())

            fg = torch.cat((fg, g.cpu()), 0)
            fp = torch.cat((fp, p.cpu()))

            batch_time.update(time.time() - end)
            end = time.time()
            if (i + 1) % 40 == 0:
                print('Extract Features: [{}/{}]\t'
                      'Time {:.3f} ({:.3f})\t'
                      'Data {:.3f} ({:.3f})\t'
                      .format(i + 1, len(dataloader),
                              batch_time.val, batch_time.avg,
                              data_time.val, data_time.avg))
    return fg, fp

def pairwise_distance(x, y):
    ## x: query features
    ## y: gallery features
    m, n = x.size(0), y.size(0)
    
    ## Euclid distance
    dist_m = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(m, n) + \
           torch.pow(y, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist_m.addmm_(1, -2, x, y.t())
    return dist_m, x.numpy(), y.numpy()

def get_features(features, query=None, gallery=None):
    if query is None and gallery is None:
        n = len(features)
        x = torch.cat(list(features.values()))
        x = x.view(n, -1)
        dist_m = torch.pow(x, 2).sum(dim=1, keepdim=True) * 2
        dist_m = dist_m.expand(n, n) - 2 * torch.mm(x, x.t())
        return dist_m

    x = torch.cat([features[f].unsqueeze(0) for f, _, _ in query], 0) ## query
    y = torch.cat([features[f].unsqueeze(0) for f, _, _ in gallery], 0) ## gallery
    m, n = x.size(0), y.size(0)
    x = x.view(m, -1)
    y = y.view(n, -1)
    
    return x, y
    

def evaluate_all(query_features, gallery_features, distmat, query=None, gallery=None,
                 query_ids=None, gallery_ids=None,
                 query_cams=None, gallery_cams=None,
                 cmc_topk=(1, 5, 10), cmc_flag=False):
    if query is not None and gallery is not None:
        query_ids = [pid for _, pid, _ in query]
        gallery_ids = [pid for _, pid, _ in gallery]
        query_cams = [cam for _, _, cam in query]
        gallery_cams = [cam for _, _, cam in gallery]
    else:
        assert (query_ids is not None and gallery_ids is not None
                and query_cams is not None and gallery_cams is not None)

    # Compute mean AP
    mAP = mean_ap(distmat, query_ids, gallery_ids, query_cams, gallery_cams)
    # print('Mean AP: {:4.1%}'.format(mAP))

    if (not cmc_flag):
        return mAP

    cmc_configs = {
        'market1501': dict(separate_camera_set=False,
                           single_gallery_shot=False,
                           first_match_break=True),}
    cmc_scores = {name: cmc(distmat, query_ids, gallery_ids,
                            query_cams, gallery_cams, **params)
                  for name, params in cmc_configs.items()}

    top_1 = top1_match(distmat, query_ids, gallery_ids, query_cams, gallery_cams)
    print('\nRank-1 Recognition Accuracy:')
    print(f'  Total # of query images: {len(query_ids)}')
    print(f'  # of query images that correctly found the same ID: {top_1.sum()}')
    print('  top-{:<4}{:12.1%} ({}/{})'.format(1, cmc_scores['market1501'][0], top_1.sum(), len(query_ids)))
    

    # for k in cmc_topk:
    #     print('  top-{:<4}{:12.1%}'.format(k, cmc_scores['market1501'][k-1]))
    return cmc_scores['market1501'], mAP, top_1


class Evaluator(object):
    def __init__(self, model):
        super(Evaluator, self).__init__()
        self.model = model

    def evaluate(self, data_loader, query, gallery, cmc_flag=False, rerank=False):
        # features, _ = extract_features(self.model, data_loader)
        features, _ = extract_features_with_progress(self.model, data_loader)
        
        
        # distmat, query_features, gallery_features = pairwise_distance(features, query, gallery)

        query_features, gallery_features = get_features(features, query, gallery)
        

        print("Saving features extracted from query images in './results/query_features.npy'...")
        np.save('./results/query_features',query_features.numpy())
        print("Saving features extracted from gallery images in './results/database_features.npy'...")
        np.save('./results/database_features',gallery_features.numpy())
        
        
        print("\nCalculating distance between query and gallery features...")
        distmat, query_features, gallery_features = pairwise_distance(query_features, gallery_features)

        print("\nSearching based on the distance...")
        results = evaluate_all(query_features, gallery_features, distmat, query=query, gallery=gallery, cmc_flag=cmc_flag)

        top1_match = results[-1]

        # 텍스트 파일 작성
        print("Saving matching results of the nearest neighbor in './results/matching_results.txt'...")
        with open('./results/matching_results.txt', 'w') as file:
            for i, (img_path, _, _) in enumerate(query):
                match_status = 'Matched (1)' if top1_match[i] else 'Not Matched (0)'
                file.write(f"{img_path.split('/')[-1]}: {match_status}\n")

        if (not rerank):
            return results

        print('Applying person re-ranking ...')
        distmat_qq, _, _ = pairwise_distance(features, query, query)
        distmat_gg, _, _ = pairwise_distance(features, gallery, gallery)
        distmat = re_ranking(distmat.numpy(), distmat_qq.numpy(), distmat_gg.numpy())
        return evaluate_all(query_features, gallery_features, distmat, query=query, gallery=gallery, cmc_flag=cmc_flag)
