# HW 3. TTS.

HW3 on Text-to-Speech using HiFi-GAN and tacotron2 for generating mels. Visit [`wandb`](https://forge.coreweave.com/wandb/cyberbazana-plata/hifi_gan/reports/TTS-HW3-Report--VmlldzoxODQzMzg0Mg?accessToken=rv66nre49u0usamam1j19diblilypgmgp7nc8g1ovikscv569tlquhhmhk7jbbwy) for a report.

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#results">Results</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

## Installation

Python 3.12.3 was used.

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

0. Install all required packages

   ```bash
   pip install -r requirements.txt
   ```

1. Install `pre-commit`:
   ```bash
   pre-commit install
   ```
   
2. Download weights.
  ```bash
!python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='cyberbazana/hw3_dla', filename='model_best.pth', local_dir='./saved/hifiv2')"
```
3. Use %env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 to load weights for models (needed for the MOS metric).

## How To Use

To train a model, run the following command:

```bash
python3 train.py -cn=baseline.yaml HYDRA_CONFIG_ARGUMENTS
```

You can change model's params in `model.yaml` for training. 

Inferece:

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

In each case, MOS is calculated. Results are stored in `data/saved/generated/inference`.

## Results

1) Lev Termen, better known as Leon Theremin was a Russian inventor, most famous for his invention of the theremin, one of the first electronic musical instruments and the first to be mass-produced. 

2) Dmitri Shostakovich was a Soviet-era Russian composer and pianist who became internationally known after the premiere of his First Symphony in 1926 and thereafter was regarded as a major composer.

3) Mihajlo Pupin was a founding member of National Advisory Committee for Aeronautics (NACA) on 3 March 1915, which later became NASA, and he participated in the founding of American Mathematical Society and American Physical Society.

4) Deep Learning in Audio course at HSE University offers an exciting and challenging exploration of cutting-edge techniques in audio processing, from speech recognition to music analysis. With complex homeworks that push students to apply theory to real-world problems, it provides a hands-on, rigorous learning experience that is both demanding and rewarding.

5) Leonard Bernstein was an American conductor, composer, pianist, music educator, author, and humanitarian. Considered to be one of the most important conductors of his time, he was the first American-born conductor to receive international acclaim.

Firstly, results generated without ground-truth audio in the same order.

[termen.wav](https://github.com/user-attachments/files/36230543/termen.wav)

[shostakovich.wav](https://github.com/user-attachments/files/36230552/shostakovich.wav)

[pupin.wav](https://github.com/user-attachments/files/36230561/pupin.wav)

[dla.wav](https://github.com/user-attachments/files/36230564/dla.wav)

[bernstein.wav](https://github.com/user-attachments/files/36230568/bernstein.wav)

MOS: 3.6921. It is worth mentioning, that the quality heavily depends on the system. In colab, dla file gets worse, especially at the end. It is due to Tacotron2 architecture.

Lastly, results generated with ground-truth audio in the same order:

[termen.wav](https://github.com/user-attachments/files/36230880/termen.wav)

[shostakovich.wav](https://github.com/user-attachments/files/36230906/shostakovich.wav)

[pupin.wav](https://github.com/user-attachments/files/36230881/pupin.wav)

[dla.wav](https://github.com/user-attachments/files/36230900/dla.wav)

[bernstein.wav](https://github.com/user-attachments/files/36230922/bernstein.wav)

MOS: 2.209. However, personally speaking, I find these recordings recognizable and quite clear.

## Credits

This repository is based on a [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
