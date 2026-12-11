# PGSFormer

This repository contains the PyTorch model implementation for the paper **PGSFormer: Structure-Aware Feature Learning and Reliable Label Evolution for Point-Supervised Remote Sensing Semantic Segmentation**.

The full implementation, including dataset preparation and configuration, training and evaluation scripts, and loss functions, will be released after the paper is published.

## Model

The model is defined in [geoseg/models/pgsformer.py](geoseg/models/pgsformer.py). It uses PyTorch, and `num_classes` sets the number of output classes.

## License and acknowledgement

The model code is released under the [Apache License 2.0](LICENSE). The encoder builds on [SMT: Scale-Aware Modulation Meet Transformer](https://github.com/AFeng-x/SMT), whose MIT notice is included in [third_party/SMT_LICENSE.txt](third_party/SMT_LICENSE.txt).
