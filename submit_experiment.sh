#
# SPDX-FileCopyrightText: Copyright © 2024 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Samy Tafasca <samy.tafasca@idiap.ch>
#
# SPDX-License-Identifier: CC-BY-NC-4.0
#

## Create a timestamp-based folder for the experiment
DATE=$(date +"%Y-%m-%d")
TIME=$(date +"%H-%M-%S")
EXPERIMENT_PATH="experiments/gooreal_det/$DATE/$TIME"
mkdir -p "$EXPERIMENT_PATH"

## Copy a code snapshot
cp -r "src" "main.py" "$EXPERIMENT_PATH"

## Switch to the experiment folder
cd "$EXPERIMENT_PATH"

## Launch experiment
# CUDA_VISIBLE_DEVICES=4,5,6,7 python main.py --config-name "config_gooreal" train.resume=true train.resume_from=/home/kong/ylq/sharingan/experiments/goosync_det/2025-10-20/17-14-59/checkpoints/last.ckpt # update accordingly
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 python main.py --config-name "config_gooreal"