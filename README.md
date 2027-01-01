# Dinkster

Build and run image, video and audio workflows on your GPU. Start with
[Dinkster Desktop](https://github.com/Kosinkadink/Dinkster-Desktop#install-and-open-desktop)
and [make a 512 x 512 PNG](#make-your-first-image) with Stable Diffusion 1.5.
You don't need a terminal, Python, ComfyUI or an account for this Desktop workflow.

## Choose how to install

- **Windows or Linux:** download [Desktop Stable 0.2.9](https://github.com/Kosinkadink/Dinkster-Desktop/releases/tag/desktop-v0.2.9).
   Verify the SHA256, then run `Setup.exe` or mark the AppImage executable and open it.
   In **Projects > Manage a local installation**, enter a name and full installation
   path. Enter `0` for the first card in **Assigned NVIDIA devices**.
   Choose **Inspect hardware and variants**, select your GPU build below,
   then **Review environment plan > Confirm and apply**.
- **Mac:** use the [CLI](#install-and-start-with-the-cli) or opt into the
   [signed Desktop 0.2.10-rc.4 preview](https://github.com/Kosinkadink/Dinkster-Desktop/releases/tag/desktop-v0.2.10-rc.4).
   The Stable 0.2.9 Mac ZIP is unsigned. Follow the [Mac installation steps](docs/install.md#desktop-app).
   On all platforms the preview starts in Home: review **Set up Dinkster** and choose **Set up**.

Stay online while setup downloads the engine, GPU runtime and node packs.
Add `--plan` to a [CLI setup command](#install-and-start-with-the-cli) to see
the missing runtime bytes and an upper bound on pack downloads without
installing. On Linux NVIDIA, allow about 25 GB for downloads, unpacking and
caches, plus 2.13 GB for the example model. Open a local project in
**Projects** and [run the example](#make-your-first-image).

### Choose your GPU

| Computer | Graphics and driver | Variant |
| --- | --- | --- |
| Windows x64 | NVIDIA CUDA 13.2, driver 580+, Turing or newer | `win-nvidia` |
| Linux x86-64 | NVIDIA CUDA 13.2, driver 580+, Turing or newer | `linux-nvidia` |
| Windows x64, older GPU or driver | NVIDIA CUDA 12.6, driver 525+, compute capability 5.0 to below 10.0 | `win-nvidia-cu126` |
| Apple Silicon, macOS 14+ | Metal (MPS) | `mac-arm64` |

Use CUDA 13.2 for RTX 50 series. The older Windows build cannot run on
those cards. Check [NVIDIA compatibility](docs/environments-and-updates.md#choosing-the-nvidia-variant)
or the [release manifest](https://github.com/Kosinkadink/Dinkster/releases) for other builds, including AMD and Intel.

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

Install the launcher and `uv` in that environment. No Desktop, Git or Node.js required.

```sh
python -m pip install dinkster uv
```

Run **one** setup command. The variant selects the CUDA build. Setup assigns
its compatible, host-visible cards automatically, using the same checks as
Home. To restrict the engine to a card, add `--gpu 0` with its `nvidia-smi`
index (or GPU UUID); repeat `--gpu` for several cards.

| Platform | Command |
| --- | --- |
| Windows NVIDIA | `dinkster setup --variant win-nvidia` |
| Linux NVIDIA | `dinkster setup --variant linux-nvidia` |
| Windows NVIDIA, CUDA 12.6 | `dinkster setup --variant win-nvidia-cu126` |
| Apple Silicon | `dinkster setup --variant mac-arm64` |

Review and confirm the Stable plan. Run `dinkster` to open the browser editor.
Open the local address printed in the terminal if the browser doesn't open.
The page can appear before the engine is ready. Wait for the nodes to load.
Next time, reactivate the same environment and run `dinkster` again.
See [installation](docs/install.md) for custom locations and offline setup.

## Make your first image

1. In **Projects**, select **Default** and choose **Open**. If the editor
   shows **Select run target** instead of **Run**, click it. Under **Runs on**,
   choose **Remember here**, select your local installation (`project` for
   the default CLI setup), then choose **Open** again.
2. Save [quickstart-sd15.json](docs/quickstart-sd15.json) with GitHub's
   **Download raw file** button. In **Search Dinkster** (`Ctrl+K`), search for
   `Import workflow`. Under **Commands**, choose **Import workflow from file**
   and select the JSON.
   The graph loads Stable Diffusion 1.5, encodes two prompts, samples an
   empty latent for 20 steps, decodes it and passes it to **Save Image**.
3. Already have `v1-5-pruned-emaonly-fp16.safetensors`? Choose
   **Storage > Add > Add a model folder** and select the folder containing
   the file. If asked what the files are, choose **Checkpoints**. Leave
   downloads off for read-only access, check **Used by** for your project
   and choose **Add folder**. Wait for the scan to finish.
4. Choose **Run**. If **Download models** opens, review the Hugging Face
   source, size and destination before choosing **Download 1 model**.
   The default destination is `~/Dinkster/Models/checkpoints`.
   Once it finishes, choose **Run** again if the job hasn't started.
   If no destination is available, configure a writable
   [model download folder](docs/install.md#model-folders).
5. In **Runs > Finished**, click a thumbnail to see the image. Look for
   `sd15_00001.png` in your output folder (normally `~/.dinkster/library/output`
   for the CLI). Save the workflow too (`Ctrl+S`). Edit the positive prompt,
   `a cinematic landscape, detailed lighting`, to try a different scene.

If Dinkster offers to download a file you have, close the prompt and click
**1 model missing > Details** to check which filename the workflow expects.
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

Save your work and let jobs finish first. Updating the Desktop app is
separate from updating the engine and packs.

- Desktop 0.2.9: in **Projects > Manage a local installation**, select your
  saved project. Set **Operation** to **Update / change variant**, then
  **Review environment plan > Confirm and apply**. For the app itself, use
  **Desktop updates > Check for updates**.
- Desktop RC4: open **Updates**, review changes and restart when prompted.
- CLI: reactivate your environment and review the plan before applying it.

| Task | Preview | Apply |
| --- | --- | --- |
| Update the managed runtime | `dinkster update --plan` | `dinkster update` |
| Return to a previous snapshot, if available | `dinkster restore-previous --plan` | `dinkster restore-previous` |

`restore-previous` needs a previous successful snapshot. A fresh install
has none until its first update. If setup fails, correct the problem and
retry setup. Keep your library. Restoring software does not restore deleted
workflows or outputs. Review any proposed substitutions before approving
an approximate restore. See [environment recovery](docs/environments-and-updates.md).
To update the launcher itself, [stop Dinkster, upgrade with pip and restart](docs/install.md#upgrade-the-pip-launcher).

## Explore the project

Dinkster is pre-release software. `main` can be ahead of Stable. Check
[model, training and ComfyUI support](SUPPORTED.md) before importing a workflow.
This repository contains the engine, CLI and [process supervisor](packages/dinkster-supervisor/README.md).
You can use the installed app without cloning its companion repositories:

- [Desktop](https://github.com/Kosinkadink/Dinkster-Desktop) hosts the [editor](https://github.com/Kosinkadink/Dinkster-Frontend).
- [Official node packs](https://github.com/Kosinkadink/dinkster-nodes) use the [inference runtime](https://github.com/Kosinkadink/dinkster-inference) to run models.
- [Environments](https://github.com/Kosinkadink/Dinkster-Environments) supplies hardware-specific Python bundles. The [registry](https://github.com/Kosinkadink/dinkster-registry-service) supplies packs and dependency locks.

For hosting, start with [authentication](docs/auth.md), [server options](docs/serve-cli.md),
[worker isolation](docs/worker-operations.md#serving-sandbox) and [multi-GPU setup](docs/multigpu-hosting.md).

## Run from source

For contributors, use a full Git clone (`git fetch --unshallow` if needed).
Follow [contributor setup](docs/install.md#develop-from-source) to choose
your GPU build. The development editor starts **without packs**. Select
[local pack sources](docs/install.md#development-packs-from-local-folders)
before trying the example. For a new pack, see [pack authoring](docs/pack-authoring.md)
and the [pack template](https://github.com/Kosinkadink/dinkster-pack-template).

Run the package README's focused checks in the managed snapshot.
See [testing](docs/testing.md) for full-suite prerequisites,
[design](DESIGN.md) for package boundaries and [hazards](docs/hazards.md)
for invariants.

## Acknowledgements

Thank you to the projects and node authors whose work shaped Dinkster:

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) is the basis of our
  [inference fork](https://github.com/Kosinkadink/dinkster-inference).
  Dinkster installs Comfy Org's `comfy-kitchen` and `comfy-angle` as published
  and uses [our fork](https://github.com/Kosinkadink/dinkster-aimdo)
  of [comfy-aimdo](https://github.com/Comfy-Org/comfy-aimdo) for GPU memory management.
  Each [release manifest](https://github.com/Kosinkadink/Dinkster/releases) lists the exact versions.
- [pyisolate](https://github.com/Comfy-Org/pyisolate) informed the Linux worker
  sandbox. [kijai's ComfyUI-MemoryVisualization](https://github.com/kijai/ComfyUI-MemoryVisualization)
  helped define which memory details Dinkster reports.
- Studying [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) and other
  custom nodes shaped the [sampler interfaces](docs/typed-execution-contracts.md).
  [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
  informed [video loading and saving](docs/video-io-design.md).
- We [package binary builds](https://github.com/Kosinkadink/dinkster-opentimelineio)
  of [OpenTimelineIO](https://github.com/AcademySoftwareFoundation/OpenTimelineIO)
  for Dinkster's Python runtime.

Please send Dinkster issues and changes to the Dinkster repository that
owns the feature, including for our forks.

## License

See the [GNU General Public License, version 3](LICENSE) in this repository.
