# Market-1501 Stage 1.2 평가

- 체크포인트 `logs/stage1_2/stage1_2.pth`
- 데이터셋 `../data/Market-1501-v15.09.15/` 아래 `query/`와 `bounding_box_test/`

프로젝트 폴더에서 실행합니다.

```bash
conda env create -f environment.yml
conda activate starlab
mkdir -p results
bash run_stage1_2.sh
```

결과는 `results/`에 저장됩니다. 기존 평가의 Rank-1 정확도는 **82.7% (2,784/3,368)**입니다.

Rank-1 계산에서는 동일 인물·동일 카메라 항목을 제외합니다. `retrieval_results.npy`는 이 제외 규칙 적용 전의 일치 여부를 담습니다. [Market-1501 논문](https://openaccess.thecvf.com/content_iccv_2015/papers/Zheng_Scalable_Person_Re-Identification_ICCV_2015_paper.pdf#page=4)
