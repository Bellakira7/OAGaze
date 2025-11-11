# OAGaze: Object-Aware Transformer for Dense-Scene Gaze Object Prediction
## Overview

This is the official Github repository for the paper "OAGaze: Object-Aware Transformer for Dense-Scene Gaze Object Prediction". Here, you will find the code, data artifacts, and model checkpoints.

## Setup
### 1. Create the Conda environment
First, we need to clone the repository 
```shell
git clone https://github.com/Bellakira7/OAGaze.git
cd sharingan
```

Next, create the conda environment and activate it after installing the necessary packages
```shell
conda env create -f environment.yaml
conda activate oagaze
```

### 2. Organize the data artifacts
In order to train models, you will need pretrained weights for the gaze encoder (ie. a ResNet18 we pre-trained on Gaze360) and ViT encoder (ie. [MultiMAE](https://github.com/EPFL-VILAB/MultiMAE) pretrained on Imagenet). For demo purposes, you will also need the checkpoint of the YOLO head detector. You can download all of them [here](https://zenodo.org/records/14066123/files/sharingan_weights.tar.gz?download=1) and put them in the folder `weights`.

The main [benchmarks](https://github.com/chenxi-Guo/TransGOP) can be downloaded from their respective sources.

## Training and Testing
This project uses PyTorch Lightning to structure the code for experimentation. The `main.py` python file is the entry point, but we use the `submit-experiment.sh` to properly setup the experiment by creating a folder (ie. `date/time`) under `experiments` to store the results. This will also take a snapshot of the code used to run the experiment.

Moreover, we use the Hydra package to organize configuration files. We provide separate configuration files for GOO-Synth (`src/conf/config_goosynth.yaml`) and GOO-Real (`src/conf/gooreal.yaml`) to reproduce the results from the paper. 

```shell
python main.py --config-name "config_goosynth"
```
Running the above command should start training on goosynth. At the end, you should get results that are similar to the paper. However, the preferred way is to copy paste that line inside the `submit-experiment.sh` and run the following command
```shell
sh submit-experiment.sh
```

You can also override parts of the default configuration file (`src/conf/config.yaml`) via command line arguments. This can be used for example to test a model on a dataset. The code below will evaluate the GooSynth model checkpoint on GooSynth's test set.

```shell
python main.py --config-name "config_goosynth" experiment.task=test test.checkpoint=checkpoints/goosynth.pt
```

<!-- ## Model Checkpoints
We provide model [checkpoints](https://zenodo.org/records/14066123/files/sharingan_checkpoints.tar.gz?download=1) for GazeFollow, VideoAttentionTarget, and ChildPlay. Place them under `checkpoints` after you download them. -->

## Acknowledgement
Parts of the code of the model architecture (including model checkpoint) were adapted from the repository [MultiMAE](https://github.com/EPFL-VILAB/MultiMAE). We are thankful to the authors for their contribution.
