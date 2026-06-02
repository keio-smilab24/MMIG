# Mobile Manipulation Instruction Generation from Multiple Images with Automatic Metric Enhancement

This repository contains the code for the paper Mobile Manipulation Instruction Generation from Multiple Images with Automatic Metric Enhancement (RA-L 2025)

Kei Katsumata, Motonari Kambara, Daichi Yashima, Ryosuke Korekata and Komei Sugiura

We consider the problem of generating free-form mobile manipulation instructions based on a target object image and receptacle image. Conventional image captioning models are not able to generate appropriate instructions because their architectures are typically optimized for single-image. In this study, we propose a model that handles both the target object and receptacle to generate free-form instruction sentences for mobile manipulation tasks. Moreover, we introduce a novel training method that effectively incorporates the scores from both learning-based and n-gram based automatic evaluation metrics as rewards. This method enables the model to learn the co-occurrence relationships between words and appropriate paraphrases. Results demonstrate that our proposed method outperforms baseline methods including representative multimodal large language models on standard automatic evaluation metrics. Moreover, physical experiments reveal that using our method to augment data on language instructions improves the performance of an existing multimodal language understanding model for mobile manipulation.


## Environment
- Python 3.8.10
- CUDA 11.1

```
(conda)
conda create --name blip2 python=3.8
conda activate blip2

(pyenv)
pyenv virtualenv 3.8.10 blip2
pyenv local blip2

pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install torch==1.10.1+cu111 torchvision==0.11.2+cu111 torchaudio==0.10.1 -f https://download.pytorch.org/whl/cu111/torch_stable.html
mkdir pretrained_models res
```

Then, in python interpreter,
```
import nltk
nltk.download()
```

## First stage training
This requires at least one GPU with more than 20GB VRAM.
```
./train_first_stage.sh
```

## First stage evaluation
```
./eval_first_stage.sh
```

## Second stage training
This requires at least one GPU with more than 20GB VRAM.
```
./train_second_stage.sh
```

## Second stage evaluation
```
./eval_second_stage.sh
```