# -*- coding: utf-8 -*-
"""
Created on Mon Oct  4 23:31:45 2021

@author: Guoyuan An
"""

import argparse
import os
import sys
from datetime import datetime

# Parse command line arguments before logging/TensorFlow initialization
parser = argparse.ArgumentParser(description='StarLab retrieval system')
parser.add_argument('--HOP', type=int, default=1, help='Hypergraph propagation hops (default: 1)')
parser.add_argument(
    '--HYPERGRAPH_PROPAGATION',
    type=int,
    default=1,
    choices=[0, 1],
    help='Enable (1) or disable (0) hypergraph propagation (default: 1)',
)
args = parser.parse_args()

# 로깅 설정
def setup_logging():
    # 로그 파일명 생성 (현재 날짜와 시간 포함)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'retrieval_log_{timestamp}.txt'
    
    # 로그 파일 열기
    log_file = open(log_filename, 'w', encoding='utf-8')
    
    # 원본 stdout 저장
    original_stdout = sys.stdout
    
    # 로그 파일과 화면에 동시 출력하는 클래스
    class Logger:
        def __init__(self, file, original_stdout):
            self.file = file
            self.original_stdout = original_stdout
        
        def write(self, text):
            self.original_stdout.write(text)
            self.file.write(text)
            self.file.flush()
        
        def flush(self):
            self.original_stdout.flush()
            self.file.flush()
    
    # stdout을 Logger로 교체
    sys.stdout = Logger(log_file, original_stdout)
    
    return log_file, original_stdout

# 로깅 시작
log_file, original_stdout = setup_logging()

try:
    # Suppress TensorFlow warnings and info messages
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=all, 1=no INFO, 2=no INFO/WARN, 3=no INFO/WARN/ERROR
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom operations

    # Import TensorFlow after setting environment variables
    import numpy as np
    import tensorflow as tf
    from hypergraph_propagation import propagate, prepare_hypergraph_propagation
    from utils.retrieval_component import connect_nodup
    tf.get_logger().setLevel('ERROR')  # Only show ERROR level messages

    HYPERGRAPH_PROPAGATION = args.HYPERGRAPH_PROPAGATION
    COMMUNITY_SELECTION = 1 if HYPERGRAPH_PROPAGATION else 0
    if HYPERGRAPH_PROPAGATION == 0:
        stage_label = "StarLab Phase 1 (Year 1) Experiment Started"
        target_map = 0.55
    else:
        stage_label = "StarLab Phase 1 (Year 3) Experiment Started"
        target_map = 0.58

    print("=" * 80)
    print(stage_label)
    print(f"Target Performance: mAP >= {int(target_map * 100)}% on ROxford hard dataset")
    print(f"Hypergraph Propagation Hops: {args.HOP}")
    print("=" * 80)

    retrieval_dataset='roxford'
    #retrieval_dataset='rparis'
    #retrieval_dataset='R1Moxford'
    #retrieval_dataset='R1Mparis'

    #COMMUNITY_SELECTION=0
    #COMMUNITY_SELECTION=1 # only calculate the uncertainty score, but do not apply geometric verification
    #Mention: to use the option COMMUNITY_SELECTION=2, you should extract the local features for all the dataset image firstly.
    #COMMUNITY_SELECTION=2 # calculate the uncertainty score. IF the score is large, use geometric verification to find a new start point

    print(f"\nLoading Roxford5k dataset and DELG features...")
    print(f"Dataset: {retrieval_dataset}")
    print(f"Hypergraph Propagation: {'Enabled' if HYPERGRAPH_PROPAGATION else 'Disabled'}")
    print(f"Community Selection: {'Enabled' if COMMUNITY_SELECTION else 'Disabled'}")

    #load the features
    if retrieval_dataset=='roxford':
        print("Loading Roxford5k features...")
        vecs=np.load('features/roxford_np_delg_features/a_global_vecs.npy').T # (2048,4993)
        qvecs=np.load('features/roxford_np_delg_features/a_global_qvecs.npy').T #(2048,70)
        print(f"Database images: {vecs.shape[1]} (feature dim: {vecs.shape[0]})")
        print(f"Query images: {qvecs.shape[1]} (feature dim: {qvecs.shape[0]})")

    elif retrieval_dataset=='rparis':
        print("Loading RParis6k features...")
        vecs=np.load('features/rparis_np_delg_features/a_global_vecs.npy').T
        qvecs=np.load('features/rparis_np_delg_features/a_global_qvecs.npy').T

    elif retrieval_dataset=='R1Moxford':
        print("Loading R1Moxford features...")
        distractors=np.load('features/distractor_np_delg_features/a_global_vecs.npy').T
        vecs=np.load('features/roxford_np_delg_features/a_global_vecs.npy').T # (2048,4993)
        vecs=np.concatenate((vecs,distractors),axis=1) #()
        del distractors
        qvecs=np.load('features/roxford_np_delg_features/a_global_qvecs.npy').T #(2048,70)

    elif retrieval_dataset=='R1Mparis':
        print("Loading R1Mparis features...")
        distractors=np.load('features/distractor_np_delg_features/a_global_vecs.npy').T
        vecs=np.load('features/rparis_np_delg_features/a_global_qvecs.npy').T # (2048,6322)
        vecs=np.concatenate((vecs,distractors),axis=1) #()
        qvecs=np.load('features/rparis_np_delg_features/a_global_qvecs.npy').T #(2048,70)

    print("Feature loading completed!")

    print(f"\n Initial similarity-based search...")
    qscores=np.dot(vecs.T,qvecs) #(4993,70)
    qranks=np.argsort(-qscores,axis=0) #(4993, 70)
    print("Initial search completed!")

    #load the ground truth file
    import dataset
    from utils.evaluate import compute_map

    print(f"\n Loading ground truth and preparing algorithms...")
    if retrieval_dataset=='roxford' or retrieval_dataset=='R1Moxford':
        print("Loading Roxford ground truth...")
        query_list, index_list, ground_truth = dataset.ReadDatasetFile('data/roxford/gnd_roxford5k.mat')
    elif retrieval_dataset=='rparis' or retrieval_dataset=='R1Mparis':
        print("Loading RParis ground truth...")
        query_list, index_list, ground_truth = dataset.ReadDatasetFile('data/rparis/gnd_rparis6k.mat')

    (_, medium_ground_truth,hard_ground_truth) = dataset.ParseEasyMediumHardGroundTruth(ground_truth) # 'ok' and 'junk'

    #prepare the hypergraph propagation
    if HYPERGRAPH_PROPAGATION==True:
        print("Preparing hypergraph propagation...")
        prepare_hypergraph_propagation(retrieval_dataset)

    #prepare the community selection
    if COMMUNITY_SELECTION>=True:
        print("Preparing community selection...")
        from community_selection import prepare_community_selection,extract_sub_graph,calculate_entropy,match_one_pair_delg,find_dominant
        import community_selection

        prepare_community_selection(retrieval_dataset, COMMUNITY_SELECTION)

    print("Algorithm preparation completed!")

    if HYPERGRAPH_PROPAGATION == 1:
        print(f"\n Processing 70 queries with hypergraph propagation...")
    else:
        print(f"\n Processing 70 queries with baseline similarity search...")
    print("=" * 60)

    # start retrieval
    total_ranks=[]
    for q in range(70):
        if q % 10 == 0:  # 10개 쿼리마다 진행상황 출력
            print(f'Processing query {q+1}/70...')

        #first search
        first_search=list(qranks[:,q])
        dominant_image=first_search[0]

        #community selection
        if COMMUNITY_SELECTION>=True:
            #calculate uncertainty
            Gs=extract_sub_graph(first_search,20) #list of set
            uncertainty=calculate_entropy(Gs)

            if COMMUNITY_SELECTION==2:
                if uncertainty >1:
                    inlier,size=match_one_pair_delg(q, first_search[0])

                    if inlier<20:
                        #change the dominant image
                        Gs=extract_sub_graph(first_search,100) # top 100
                        dominant_image=find_dominant(Gs,first_search,q)

        #hypergraph propagation
        if HYPERGRAPH_PROPAGATION==True:
            rank_list=propagate([dominant_image], args.HOP)  # HOP 인자 전달
            #get the final rank
            final_ranks=connect_nodup(rank_list,first_search)
        else:
            final_ranks=first_search

        total_ranks.append(final_ranks)
        new_ranks_=np.array(final_ranks).reshape((1,-1))
        medium_metrics = compute_map(new_ranks_.T, [medium_ground_truth[q]])
        hard_metrics = compute_map(new_ranks_.T, [hard_ground_truth[q]])
        
        # 각 쿼리마다 개별 mAP 출력
        print(f'Query {q+1}/70: Medium mAP={medium_metrics[0]:.4f}, Hard mAP={hard_metrics[0]:.4f}')
        
        # 10개 쿼리마다 성능 요약 출력 제거

    print("All queries processed!")

    print(f"\n[Final Performance Evaluation]")
    total_ranks_=np.array(total_ranks)
    medium_metrics = compute_map(total_ranks_.T, medium_ground_truth)
    hard_metrics=compute_map(total_ranks_.T,hard_ground_truth)
    print(f"Overall Hard mAP: {hard_metrics[0]:.4f}")

    # 목표 달성 여부 확인
    if hard_metrics[0] >= target_map:
        print(f"Target achieved! Target: {target_map:.2f}, Result: {hard_metrics[0]:.4f}")
    else:
        print(f"Target not achieved. Target: {target_map:.2f}, Result: {hard_metrics[0]:.4f}")

    if COMMUNITY_SELECTION==2:
        print(f"RANSAC executions: {community_selection.N_RANSAC}")

    print(f"\nLog saved to: {log_file.name}")
finally:
    # 로깅 정리 (예외 발생 시에도 stdout 복구 및 로그 파일 닫기)
    sys.stdout = original_stdout
    log_file.close()