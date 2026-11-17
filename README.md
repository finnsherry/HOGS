# 🐷 HOGS 🐷
This repository contains code to perform higher order gaussian splatting (HOGS) as described in [[1]](#1). The results of [[1]](#1) can be reproduced with the `denoising.ipynb` notebook in the `experiments` directory.

## Installation
The core functionality of this repository requires (in brackets the versions that we used):
* `python` (3.14.4)
* `torch` (2.13.0+cu132)
* `numpy` (2.5.2)
* `scipy` (1.18.0)
* `tqdm` (4.70.0)

To reproduce the experiments, one additionally needs (in brackets the versions that we used):
* `jupyter` (1.1.1)
* `matplotlib` (3.11.1)

The code can be installed as a package into your python environment by executing
```
pip install -e .
```
in the root directory of this repository. 

## Functionality
The main functionality is as follows:
| Method | Description |
| ------ | ----------- |

## Cite
If you use this code in your own work, please cite our paper:

<a id="1">[1]</a> "Higher Order Gaussian Splatting."
```
@misc{HOGS,
  title =        {{Higher Order Gaussian Splatting 🐷}}
}
```