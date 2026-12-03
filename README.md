# QARC

QARC is a question-guided reasoning and calibration framework for Continual Audio-Visual Question Answering (CAVQA), designed to mitigate catastrophic forgetting while adapting to evolving tasks.
## 1. Environment


```bash
conda create -n qarc python=3.10 -y
conda activate qarc
pip install -r requirements.txt
```


## 2. Data Preparation


```text
QARC/
├── data/
│   └── split_avqa/
│       └── json/
│           ├── train_*.json
│           ├── val_*.json
│           └── test_*.json
├── dataset/ 
│   └── split_avqa/                     
├── features/
│   └── split_avqa/
│       ├── train/
│       │   ├── vggish/            
│       │   └── resnet18/          
│       └── test/
│           ├── vggish/
│           └── resnet18/
├── encoder/                       
├── save/                          
├── dataset.py
├── extract_features.py
├── qarc.py
├── train.py
├── requirements.txt
└── README.md
```


## 3. Training and Evaluation

Run the following command from the repository root:

```bash
python train.py
```


Checkpoints are saved to `save/split_avqa/audio-visual/`. Evaluation results, including AP and Forget, are recorded in `save/fig/split_avqa/audio-visual/performance_data.json`.


