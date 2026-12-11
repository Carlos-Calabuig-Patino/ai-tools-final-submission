# AI Tools Final Project

Carlos Calabuig Patino and Kassidy Fonk compared models for classifying lymphoma tissue images. They also evaluated tennis shot direction as a second project proposal.

| Project | Contributions | Documentation |
|---|---|---|
| Malignant lymphoma classification | Kassidy built the baseline CNN, its global average pooling variant, and the VGG16 transfer model. Carlos built the multi-scale CNN. | [Data and ROSIE scores](malignant-lymphoma-classification/README.md) · [Model architectures](malignant-lymphoma-classification/scripts/README.md) |
| Tennis shot direction | Carlos built the decision-tree baseline and a deeper candidate. | [Data and scores](tennis-shot-direction/README.md) · [Model architectures](tennis-shot-direction/scripts/README.md) |

## Setup

For a Git checkout, install Git and Git LFS. Copy the clone URL from the repository’s **Code** menu, then run these commands in a terminal, substituting that URL. An extracted ZIP with full TIFF images can be used directly.

```bash
git lfs install --skip-repo
git clone "PASTE_CLONE_URL_HERE" ai-tools-final-project
cd ai-tools-final-project
git lfs pull
```

Run the remaining commands from the project root. Tennis uses only the Python 3 standard library. For lymphoma, use a Python version supported by TensorFlow and create a virtual environment. In Bash on Linux or ROSIE, run the following commands. VGG16 also downloads ImageNet weights on its first run unless they are already cached.

```bash
python3 -m venv ~/venvs/ai-tools
source ~/venvs/ai-tools/bin/activate
python -m pip install tensorflow numpy 'Pillow>=9.1'
```

## Run a model

Both projects train on their fixed training split and report validation macro F1. Select a script from the architecture tables above. For example, run the lymphoma baseline locally with the following command.

```bash
python malignant-lymphoma-classification/scripts/baseline.py
```

On the MSOE network or VPN, open a shell in the [ROSIE portal](https://dh-ood.hpc.msoe.edu), enter the checkout, and activate the environment. Submit the same script to a compute node with the command below. Adjust the CPU, memory, and time request for the selected model.

```bash
srun --partition=teaching --cpus-per-task=4 --mem=8G --time=01:00:00 \
  python -u malignant-lymphoma-classification/scripts/baseline.py
```

Append `--test` only for final held-out evaluation. Record the script, revision, arguments, and scores for each run. VGG16 also saves the trained model as `vgg16_lymphoma.keras` in the working directory.
