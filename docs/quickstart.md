# Browser editor quickstart

For Desktop or a pip installation, start with the [product guide](../README.md)
and skip to [Generate a first image](#generate-a-first-image). The setup and
launch commands below are for contributors with a full Git clone.

## Install

Install [Git](https://git-scm.com/downloads) and
[uv](https://docs.astral.sh/uv/getting-started/installation/). Choose your
[GPU build](../README.md#choose-your-gpu). Replace `linux-nvidia` below with
`win-nvidia` or `win-nvidia-cu126` on Windows, or `mac-arm64` on Apple Silicon.

```sh
git clone https://github.com/Kosinkadink/Dinkster.git
cd Dinkster
uv run --no-project python scripts/develop.py setup --variant linux-nvidia --yes
```

Setup prepares a contributor snapshot in the sibling `.<checkout-name>-development`
environment. See [contributor prerequisites](install.md#develop-from-source).

The scripts create the local library under `~/.dinkster`
(`%USERPROFILE%\.dinkster` on Windows). Set `DINKSTER_HOME` before launch to
choose another writable location. They preserve model mounts and output files.
They select a live contributor engine, not published setup or standalone
installed packs. The terminal and served node catalog label this mode as
unreviewed and not exactly restorable. Dependency changes require setup again;
engine source edits need only a stop/start. For explicit live pack/library inputs
and captured snapshots that can be restored, see
[development packs](install.md#development-packs-from-local-folders).

## Launch

Use your NVIDIA GPU index from `nvidia-smi` in place of `0`. On Apple Silicon
omit `--gpu 0` to use MPS. Substitute `python3` if needed.

```sh
python scripts/develop.py start --gpu 0 --yes
```

Open `http://127.0.0.1:3639` in your browser. The application, API, and event
connections all use that origin. The launcher selects no packs, so an empty
editor with zero node schemas is healthy. To run nodes, select the required
pack folders through [development setup](install.md#development-packs-from-local-folders);
pack locations do not have to be inside the engine checkout. Published setup
still selects its registry defaults separately.
The process supervisor keeps the engine running after the launcher returns.

Use `python scripts/develop.py stop --yes` to stop the engine. If the default
port is busy, add `--port 4640` to the start command and open that port instead.

![The browser editor after launch](quickstart.png)

## Generate a first image

The workflow uses `dinkster-models`, `dinkster-conditioning`, `dinkster-latent`,
`dinkster-sampling` and `dinkster-image`. Published setup includes these
packs by default. For a source checkout, select them through
[development setup](install.md#development-packs-from-local-folders) first.
The source launcher alone selects no packs.

Open your project. If **Select run target** appears instead of **Run**, click
it to open **Projects**. Choose **Remember here**, select your installation
and choose **Open**. Save the [SD 1.5 quickstart workflow](quickstart-sd15.json).
In **Search Dinkster** (`Ctrl+K`), find **Import workflow from file** under
**Commands** and select the JSON.

If you already have the checkpoint, open **Storage > Add > Add a model folder**.
Select the folder containing the file and choose **Checkpoints** if asked for
the kind. Leave downloads off for read-only access, choose **Add folder** and
wait for the scan to finish. See [model folders](install.md#model-folders)
for operator permissions, project visibility and download settings.

Select **Run**. If the checkpoint is missing,
review the pinned Hugging Face source, file size (about 2.13 GB) and destination
before approving the download of `v1-5-pruned-emaonly-fp16.safetensors`.
The default folder is `~/Dinkster/Models/checkpoints`
(`%USERPROFILE%\Dinkster\Models\checkpoints` on Windows). Run again if needed.

No ComfyUI checkout or server is required. See the
[Apple Silicon limits](supported/cpu-and-apple-silicon-hosts.md) for MPS.

To build the same graph manually on the empty canvas:

1. Load the checkpoint with `Load Checkpoint`.
2. Enter positive and negative text in the two `CLIP Text Encode` nodes.
3. Connect `Empty Latent Image`, the model, and both conditioning outputs to
   `KSampler`.
4. Decode the sampled latent with `VAE Decode` and connect it to `Save Image`.
5. Select **Run** and wait for the image preview and saved output.

If **1 model missing** persists, open it and choose **Details** to check the
expected filename. Check that **Storage** recognizes the checkpoint folder
and that the project has it enabled. Restart the engine if prompted.

This is the default SD 1.5 graph: checkpoint loader, two text encoders, empty
latent image, sampler, VAE decoder, and image saver. No ComfyUI checkout or
server is part of the native launch.
