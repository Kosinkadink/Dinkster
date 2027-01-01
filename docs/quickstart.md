# Browser editor quickstart

For Desktop or a pip installation, start with the [product guide](../README.md)
and skip to [Generate a first image](#generate-a-first-image). The setup and
launch commands below are for contributors with a full Git clone.

The source run script starts the engine and browser frontend on one loopback
origin, prepares missing or stale pack catalogs, and opens the editor. These
source-checkout steps work on Windows x64, Linux x64, and Apple Silicon with
macOS 14 or newer. Intel macOS is unsupported.

## Install

Install [Git](https://git-scm.com/downloads). Clone Dinkster, then run one command:

```sh
git clone https://github.com/Kosinkadink/Dinkster.git
cd Dinkster
./run.sh
```

On Windows, replace `./run.sh` with:

```powershell
.\run.ps1
```

If PowerShell blocks local scripts, use
`powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1`.
If uv is missing, the script installs it using the
[official installer](https://docs.astral.sh/uv/getting-started/installation/)
in `~/.local/bin` (`%USERPROFILE%\.local\bin` on Windows), without sudo,
administrator rights, or shell-profile changes. Linux needs curl or wget
for this download. The installed uv is available immediately to the script.
The script installs the pinned frontend wheel and prepares a contributor development
snapshot in the sibling `.<checkout-name>-development` environment, then opens the
editor. Its Python, torch and tools are separate from the checkout's uv environment.
It does not need the Desktop app or a separate frontend checkout. Windows verifies
the runtime's [SQLite mapped-shm recovery](install.md#windows-interpreter).
The first run downloads dependencies and can take several minutes.
Linux and Windows default to CPU; Apple Silicon uses `mac-arm64` with MPS.
For another host-compatible variant, run `python scripts/develop.py setup
--variant NAME --yes` explicitly and start that environment with the development
commands rather than rerunning the CPU-default launcher.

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

```sh
./run.sh
```

Use `.\run.ps1` on Windows. After `git pull`, run the same command to
refresh the development snapshot and pick up any new frontend pin.

The editor opens at `http://127.0.0.1:3639`. Its application, API, and event
connections all use that origin. The launcher selects no packs, so an empty
editor with zero node schemas is healthy. To run nodes, select the required
pack folders through [development setup](install.md#development-packs-from-local-folders);
pack locations do not have to be inside the engine checkout. Published setup
still selects its registry defaults separately.
The process supervisor keeps the engine running after the launcher returns.

Use `python scripts/develop.py stop --yes` to stop the engine. If the default port is busy,
run `./run.sh --port 4640` (`.\run.ps1 --port 4640` on Windows).
Use `--no-browser` on a headless machine and
open the printed URL from a browser on that machine.

For a manual source launch without the script, see
[develop from source](install.md#develop-from-source). For managed published
snapshots, use the environment commands rather than the source launcher.

![The browser editor after the one-command launch](quickstart.png)

## Generate a first image

The workflow uses `dinkster-models`, `dinkster-conditioning`, `dinkster-latent`,
`dinkster-sampling` and `dinkster-image`. Published setup includes these
packs by default. For a source checkout, select them through
[development setup](install.md#development-packs-from-local-folders) first.
The source launcher alone selects no packs.

If you already have the checkpoint, open **Storage > Add > Add a model folder**
before running. Add your existing models root with downloads off for read-only
access. See [model folders](install.md#model-folders) for operator permissions,
project visibility and download settings.

Wait for the checkpoint scan to finish. Save the
[SD 1.5 quickstart workflow](quickstart-sd15.json), choose **Import workflow
from file** in the editor and select **Run**. If the checkpoint is missing,
review the pinned Hugging Face source, file size (about 2.13 GB) and destination
before approving the download of `v1-5-pruned-emaonly-fp16.safetensors`.
The default folder is `~/Dinkster/Models/checkpoints`
(`%USERPROFILE%\Dinkster\Models\checkpoints` on Windows). Run again if needed.

The run scripts select the execution interpreter automatically, including
during pack-catalog preparation. No ComfyUI checkout or server is required.
CPU and Apple Silicon model sampling remains subject to the
[supported host boundaries](supported/cpu-and-apple-silicon-hosts.md).

To build the same graph manually on the empty canvas:

1. Load the checkpoint with `Load Checkpoint`.
2. Enter positive and negative text in the two `CLIP Text Encode` nodes.
3. Connect `Empty Latent Image`, the model, and both conditioning outputs to
   `KSampler`.
4. Decode the sampled latent with `VAE Decode` and connect it to `Save Image`.
5. Select **Run** and wait for the image preview and saved output.

In `Load Checkpoint`, use **Browse** to select the checkpoint. If it is missing,
check that **Storage** recognizes the checkpoint folder and that the project
has it enabled. Restart the engine if prompted.

This is the default SD 1.5 graph: checkpoint loader, two text encoders, empty
latent image, sampler, VAE decoder, and image saver. No ComfyUI checkout or
server is part of the native launch.
