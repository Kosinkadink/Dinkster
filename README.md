# Dinkster

Build image, video and audio workflows on your computer. Connect nodes in
the editor, run the graph locally and save it to use again. For example,
the [first image](#make-your-first-image) workflow turns a text prompt into
a 512 x 512 PNG. Change the prompt and run it again to compare results.

Dinkster is pre-release software. **Stable** is the regular release channel.
This repository's `main` branch can be ahead of [published engines](https://github.com/Kosinkadink/Dinkster/releases).
Check [supported models, training and ComfyUI compatibility](SUPPORTED.md)
before bringing over an existing workflow. The example needs neither a
ComfyUI installation nor a Dinkster account.

## Choose how to install

- **Desktop** gives you an app window and guided setup without a terminal
  or a separate Python installation. Follow the [Desktop download and setup guide](https://github.com/Kosinkadink/Dinkster-Desktop#install-and-open-desktop)
  for your release. Stable 0.2.9 starts in **Projects > Manage a local installation**;
  the 0.2.10-rc.4 preview starts in Home. On Mac, use the CLI or a
  [signed and notarized build](docs/install.md#desktop-app). The 0.2.9 ZIP is unsigned.
- **CLI** opens the editor in your browser and lets you
  [run saved workflows from a terminal](docs/install.md#install-from-pip).
  Use the commands below. You do not need Desktop, Git or Node.js.

Both paths download an engine and packs (collections of nodes). Stay online
for setup. Review the download sizes, leave space for unpacking and budget
separately for models. The example checkpoint takes another 2.13 GB.

| Computer | CPU or Apple Silicon | GPU variants in engine 0.0.27 |
| --- | --- | --- |
| Windows x64 | `win-cpu` | `win-nvidia`, `win-nvidia-cu126`, `win-amd`, `win-intel` |
| Linux x86-64 | `linux-cpu` | `linux-nvidia`, `linux-amd`, `linux-intel` |
| macOS 14+ on Apple Silicon | `mac-arm64` (MPS) | No CUDA or Intel Mac support |

Choose a variant that matches your device and driver. A published build
does not mean every model runs on that device. Check the
[NVIDIA driver requirements](docs/environments-and-updates.md#choosing-the-nvidia-variant)
and [CPU and Mac limits](docs/supported/cpu-and-apple-silicon-hosts.md).
If unsure on Windows or Linux, start with CPU. Sampling will be slower.

## Install and start with the CLI

Use Python 3.12 or newer with `venv` and pip. In a writable folder, create
and activate a virtual environment for the launcher.

Linux or macOS:

```sh
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Replace `linux-cpu` with your variant above. Setup uses `uv` to install
the managed runtime separately from the launcher. Review the Stable plan
and confirm it before starting Dinkster.

```sh
python -m pip install dinkster uv
dinkster setup --variant linux-cpu
dinkster
```

Open the local address printed in the terminal if the browser doesn't open.
The page can appear before the engine is ready. Wait for the nodes to load.
Next time, reactivate the same environment and run `dinkster` again.
See [installation](docs/install.md) for custom locations and offline setup.

## Make your first image

1. Open a local project. Save [quickstart-sd15.json](docs/quickstart-sd15.json)
   with GitHub's **Download raw file** button. In the editor, choose
   **Import workflow from file** and select the JSON.
   The graph loads Stable Diffusion 1.5, encodes two prompts, samples an
   empty latent for 20 steps, decodes it and passes it to **Save Image**.
2. Already have `v1-5-pruned-emaonly-fp16.safetensors`? Choose
   **Storage > Add > Add a model folder**, select your existing models root
   and leave downloads off for read-only access. Check **Used by** for your
   project and choose **Add folder**. Wait for `checkpoints` to finish
   scanning before running, or an existing file may still appear missing.
3. Choose **Run**. If the exact file is missing, review the Hugging Face
   source, size and destination before approving the model download.
   Once it finishes, choose **Run** again if the job hasn't started.
   If no destination is available, configure a writable
   [model download folder](docs/install.md#model-folders).
4. Look for the preview and an image with the `sd15` prefix in your output
   folder (normally `~/.dinkster/library/output` for the CLI). Choose **Save**
   to keep the workflow too. Reopen it and edit the positive prompt,
   `a cinematic landscape, detailed lighting`, to try a different scene.

If the checkpoint is still missing, use **Browse** in **Load Checkpoint**.
If nodes are missing, check the installed packs against the
[workflow walkthrough](docs/quickstart.md#generate-a-first-image).

Prefer the terminal? Once the model is available, run these commands in
the folder containing the downloaded JSON. This uses the default local
project and the engine address from setup. `check` validates without
queueing; `run` submits a new job and reports the saved file.

```sh
dinkster workflow check quickstart-sd15.json --engine http://127.0.0.1:3639 --project default
dinkster workflow run quickstart-sd15.json --engine http://127.0.0.1:3639 --project default
```

## Update or recover

Save your work and let jobs finish first. Desktop app updates are separate
from engine and pack changes. Use the controls for your [Desktop version](https://github.com/Kosinkadink/Dinkster-Desktop#readme).
With the CLI, reactivate your environment and review each plan before applying it:

| Task | Preview | Apply |
| --- | --- | --- |
| Update the managed runtime | `dinkster update --plan` | `dinkster update` |
| Return to a previous snapshot, if available | `dinkster restore-previous --plan` | `dinkster restore-previous` |

If setup fails, correct the reported prerequisite or download problem and
retry setup. Keep your library. Restoring software does not restore deleted
workflows or outputs. Review any proposed substitutions before approving
an approximate restore. See [environment recovery](docs/environments-and-updates.md).
To update the launcher itself, [stop Dinkster, upgrade with pip and restart](docs/install.md#upgrade-the-pip-launcher).

## Explore the project

This repository contains the engine, CLI and [process supervisor](packages/dinkster-supervisor/README.md).
You can use the installed app without cloning its companion repositories:

- [Desktop](https://github.com/Kosinkadink/Dinkster-Desktop) hosts the [editor](https://github.com/Kosinkadink/Dinkster-Frontend).
- [Official node packs](https://github.com/Kosinkadink/dinkster-nodes) use the [inference runtime](https://github.com/Kosinkadink/dinkster-inference) to run models.
- [Environments](https://github.com/Kosinkadink/Dinkster-Environments) supplies hardware-specific Python bundles. The [registry](https://github.com/Kosinkadink/dinkster-registry-service) supplies packs and dependency locks.

For hosting, start with [authentication](docs/auth.md), [server options](docs/serve-cli.md),
[worker isolation](docs/worker-operations.md#serving-sandbox) and [multi-GPU setup](docs/multigpu-hosting.md).

## Run from source

For contributors, use a full Git clone (`git fetch --unshallow` if needed).
Follow the [source quickstart](docs/quickstart.md) to launch with `./run.sh`
or `.\run.ps1`. The development editor starts **without packs**. Select
[local pack sources](docs/install.md#development-packs-from-local-folders)
before trying the example. For a new pack, see [pack authoring](docs/pack-authoring.md)
and the [pack template](https://github.com/Kosinkadink/dinkster-pack-template).

For package work, follow [contributor setup](docs/install.md#develop-from-source)
and run the package README's focused checks in the managed snapshot.
See [testing](docs/testing.md#cpu-checks) for full-suite prerequisites,
[design](DESIGN.md) for package boundaries and [hazards](docs/hazards.md)
for invariants.
