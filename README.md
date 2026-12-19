# EvolveGCNOi_CPM

This is the implementation of `EvolveGCNOi_CPM` model defined in
`State of the Art and First Synthetic Dataset for Misbehavior Detection with Collective Perception in [C-]V2X Networks`
paper.

Please kindly cite the paper as

```bibtext
@inproceedings{yuce2025state,
  title={State of the Art and First Synthetic Dataset for Misbehavior Detection with Collective Perception in [C-]V2X Networks},
  author={Yuce, Mehmet Fatih and Erturk, Mehmet Ali and Aydin, Muhammed Ali},
  booktitle={2025 IEEE 36th Annual International Symposium on Personal, Indoor and Mobile Radio Communications (PIMRC)},
  year={2025},
  organization={IEEE} 
}
```

# Data correction (December 2026): dataset version 3

Versions 1 and 2 of the Mendeley dataset ([10.17632/n975twtvx9](https://doi.org/10.17632/n975twtvx9)) carry a unit error
in the synthetic CPM layer (`cpm_generation.ipynb`): BurST-ADMA gives `x`/`y` in degrees of longitude/latitude, but the
generator treated them as metres. The detected object position received noise `N(0, 1)` in degrees (about 111 km; median
error over all 22.5 million detections 116.6 km), and the sensor range query used 30-80 degrees, so each vehicle reported
its whole traffic cluster (only 2.3% of the detections lie within the advertised range). Version 2 is derived from the
version 1 graph and inherits the error.

`cpm_generation_fixed.py` projects positions to a local metric frame, applies the range query and a 1 m position noise
there, and writes the corrected table in the version 1 columns and units (version 3, seed 42):

```bash
python cpm_generation_fixed.py --src data/burst_adma_with_clusters_in_time.csv --out data/v3
```

Results reported on versions 1-2 used the erroneous object fields.

# Steps

The model generation consists of three stages.

- Adding clustering information to BURST-Adma dataset's each timestep.
- Generating Graph Neural Networks (GNNs) dataset
- Hyperparameters search
- Model tries

# Setup

Get cuda version

```bash
nvcc --version

nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2022 NVIDIA Corporation
Built on Wed_Jun__8_16:49:14_PDT_2022
Cuda compilation tools, release 11.7, V11.7.99
Build cuda_11.7.r11.7/compiler.31442593_0
```

## Installing `conda`

From: https://docs.anaconda.com/miniconda/

```bash
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
```

Do not forget to update .bashrc
## To Yaml
```
conda env export  > export.yaml
```
## From Yaml

```bash
conda env create --name egcnoi_env --file=export.yaml
conda activate egcnoi_env
```

## From Command Line (Not properly tested!)

```bash
conda create --name egcnoi python=3.10.9 ipython
conda activate egcnoi

# conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia

# conda install pyg -c pyg
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv torch-geometric -f https://data.pyg.org/whl/torch-1.13.1+cu117.html

pip install torch-geometric-temporal

conda install -c anaconda pandas
conda install -c anaconda numpy

conda install -c conda-forge matplotlib
conda install -c anaconda seaborn
conda install -c conda-forge scikit-learn
conda install -c conda-forge tqdm
conda install -c anaconda ipywidgets

pip install hiddenlayer
pip install torchviz
conda install -c conda-forge ipympl
```

## Adding Clustering Information to BURST-Adma Dataset's each Timestep.

[add_clustering_information.ipynb](./add_clustering_information.ipynb)

![Imported Data Folder](./docs/imported_data_folder.png)

# Generating Graph Neural Networks (GNNs) dataset

[generate_gnn_datasets.ipynb](./generate_gnn_datasets.ipynb)

![Generated Files](./docs/generated_files.png)

# Hyperparameters search

[hyper_parameter_search.ipynb](./hyper_parameter_search.ipynb)

![Hyper parameter search](./docs/hyper_parameter_search.png)

# Model Tries

`model_tries.py` and `model_tries.ipynb` contains manual tests that can be
conducted for experiemntations.
