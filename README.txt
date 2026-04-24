Project Title:
A Closer Look at Unsupervised Evaluation of Self-Supervised Representations for Fruit Quality Classification


1. Project structure

GT/
├── __init__.py
├── backbone.py
├── datasets.py
├── registry.py
├── train.py
├── transforms.py

Main program entry:
- train.py


2. Hardware dependencies

Recommended hardware:
- NVIDIA GPU for training
- Recommended VRAM: 24 GB or above
- Recommended system memory: 32 GB RAM or above

Development / experiment environment used in this project:
- Ubuntu 22.04
- CUDA 12.4
- NVIDIA RTX 4090 GPU
- Intel Core i9-13900K CPU


3. Software dependencies

Required software:
- Python 3.10 or above
- PyTorch
- torchvision
- timm
- lightly
- numpy
- scikit-learn
- matplotlib

Optional but recommended:
- CUDA-compatible GPU environment
- pip for package installation

Install all dependencies with:

pip install -r requirements.txt


4. Compilation / build instructions

This project is implemented in Python.

No separate compilation step is required.
You only need to install the required Python dependencies before running the scripts.


5. Dataset preparation

Place the training dataset under the directory "datasets", pretrain datasets is FruitQuality Classification, OOD testing datasets is FruitVision

Example:
./datasets/pretrain

Please make sure the dataset path is correct before running the program.


6. How to run the program

Open a terminal in the project root directory and run one of the following pretrain commands, warning: this commands are all used to pretrain the model, if you wanner to evaluate, please go to the "downstream" folder to look at the details.

(1) Train MAE
python train.py \
  --algo mae \
  --mae_backbone vit_base_patch16_224 \
  --data_dir ./datasets/pretrain \
  --save_dir your/dir \
  --exp_name mae_20000 \
  --batch_size 64 \
  --num_workers 8 \
  --max_epochs 50 \
  --lr 1.5e-4

(2) Train BYOL
python train.py \
  --algo byol \
  --data_dir ./datasets/pretrain \
  --save_dir your/dir \
  --exp_name byol_20000 \
  --batch_size 256 \
  --num_workers 8 \
  --max_epochs 50 \
  --lr 0.06

(3) Train DINOv2
python train.py \
  --algo dinov2 \
  --dinov2_backbone vit_small_patch16_224 \
  --data_dir ./datasets/pretrain \
  --save_dir your/dir \
  --input_size 224 \
  --batch_size 32 \
  --num_workers 8 \
  --max_epochs 2 \
  --lr 1e-4 \
  --precision 16-mixed \
  --seed 42

(4) Train MoCo v3
python train.py \
  --algo mocov3 \
  --data_dir ./datasets/pretrain \
  --save_dir your/dir \
  --exp_name mocov3_20000 \
  --batch_size 256 \
  --num_workers 8 \
  --max_epochs 50 \
  --lr 0.06 \
  --mocov3_queue_size 65536 \
  --mocov3_temperature 0.2

(5) Train DINO
python train.py \
  --algo dino \
  --data_dir ./datasets/pretrain \
  --save_dir your/dir \
  --exp_name dino_20000 \
  --batch_size 64 \
  --num_workers 8 \
  --max_epochs 50 \
  --lr 0.06 \
  --dino_out_dim 65536 \
  --dino_warmup_teacher_temp_epochs 10 \
  --dino_teacher_temp 0.04 \
  --dino_student_temp 0.1 \
  --dino_local_size 96 \
  --dino_local_crops 6


7. Output files

The program saves outputs to the directory "outputs".

Typical outputs may include:
- trained checkpoints
- logs
- experiment results

Please check the output directory after training finishes.
