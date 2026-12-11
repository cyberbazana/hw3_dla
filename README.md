# HW 3. TTS.

HW3 on Text-to-Speech using HiFi-GAN and tacotron2 for generating mels. Visit [`wandb`](link) for a report.

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#results">Results</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

## Installation

0. (Optional) Create and activate new environment using [`conda`](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html) or `venv` ([`+pyenv`](https://github.com/pyenv/pyenv)).

   a. `conda` version:

   ```bash
   # create env
   conda create -n project_env python=PYTHON_VERSION

   # activate env
   conda activate project_env
   ```

   b. `venv` (`+pyenv`) version:

   ```bash
   # create env
   ~/.pyenv/versions/PYTHON_VERSION/bin/python3 -m venv project_env

   # alternatively, using default python version
   python3 -m venv project_env

   # activate env
   source project_env/bin/activate
   ```

1. Install all required packages

   ```bash
   pip install -r requirements.txt
   ```

2. Install `pre-commit`:
   ```bash
   pre-commit install
   ```

## How To Use

To train a model, run the following command:

```bash
python3 train.py -cn=baseline.yaml HYDRA_CONFIG_ARGUMENTS
```

You can change model's params in `model.yaml` for training. 

For example, to get audio samples from texts without ground-truth audio:

```bash
python3 synthesize.py inferencer.mode=synthesize datasets.inference.data_dir=path/to/dataset
```

Inside path/to/dataset: folder `transcriptions` with txt.

If you want to use audio to get Mel, then run:

```bash
python3 synthesize.py inferencer.mode=resynthesize datasets.inference.data_dir=path/to/dataset datasets.inference.audio_dir=path/to/audio
```

Inside path/to/audio there are no folders, only wavs with corresponding txt names in path/to/dataset.

If you want to get audio from your text without complicated operations:

```bash
python3 synthesize.py "inferencer.text=\"Text\"" inferencer.from_pretrained=saved/hifiv2/model_best.pth
```

In each case, MOS is calculated.

## Results


## Credits

This repository is based on a [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
