# Using the workbench

## First run

1. Open a training template and save a named recipe. Choose the task and network, then select the data. Image restoration accepts prepared pairs or on-the-fly degradation. Recurrent restoration uses sequences. Classification, semantic segmentation and COCO detection use their respective task settings and dataset formats.
2. Check the recipe and inspect the data. The paired-data inspector checks names and geometry; the alignment tool measures possible displacement in a selected pair. Whole-image tasks can inspect class folders, segmentation labels or COCO annotations. Check the reported coverage when using a sampled audit.
3. To capture the prepared training pair after augmentation, set `logger.training_sample_steps: [1]`. The resulting raw tensors preserve their dtype and range. Start the run or place it in the queue. The run page shows its log, measured validation scores and available files. Numbered checkpoints support resuming. Studies prepare controlled variants with matched seeds. Curricula connect successive stages using full training state or selected weights.
4. Select a completed checkpoint for prediction or holdout evaluation. Evaluation uses the CPU by default. An explicit CUDA evaluation reserves the managed training slot while it runs. A recorded paired comparison checks source identities and metric definitions. For offline evaluations, the CLI accepts `job:ID` as either side of `compare`. Autoencoder predictions reconstruct the observed image. Temporal models predict the center of each complete window from a folder of numbered frames; different scene prefixes stay separate.

In **Options → Training**, open the arrow beside `optim_g.type` to browse the installed optimizers, or type a name directly. After installing a trainer extension, use **Read the lists again** in the trainer environment dialog to refresh the choices.

For a first run without an image dataset, open **TabularRegression / Tabular_MLP**. Two small CSV files ship with the template. It learns a rectangle's perimeter from its width and height, evaluates on four different rectangles, and keeps the weights with the lowest validation RMSE. To inspect the columns, ranges and overlap between splits, select **Runs → Analysis jobs → New analysis job → Data audit** with the recipe open. Prediction accepts a CSV with just the feature columns. The JSON result names the targets in network output order.

After installing a local architecture or objective, run `./trainner-gui catalog --refresh` to discover its options. CLI commands also expose examples of the data and checkpoint workflows:

```sh
./trainner-gui split-data recipe.yml --validation-fraction 0.1 --group-by scene
./trainner-gui extract-patches recipe.yml --split train --crop-size 96 --stride 80
./trainner-gui convert-weights checkpoint.pth --payload params_ema
./trainner-gui frontier RUN_ID --dataset Set5 --x psnr --y lpips --available-only
./trainner-gui average-checkpoints RUN_ID net_g 20000 25000 30000
```

Split the sources first when train and validation will use disjoint scenes. Extract patches separately from each resulting dataset. Patch sizes and strides use low-resolution pixels.

For pre-made image pairs, choose `PairedImageDataset` with `io_backend: {type: zip}`. Select one ordinary ZIP in `dataroot_gt` and leave `dataroot_lq` empty. The two quality folders can be anywhere in the archive at the same depth. Their names are case-insensitive. For example, `release/train/HR/episode01/0001.png` pairs with `release/train/LR/episode01/0001.png`. The high-quality folder can be named HQ, HR or GT, and the low-quality folder LQ or LR. Images match by relative path and filename stem. Use `filename_tmpl: '{}x2'` if the LR filenames end in `x2`. Optional manifest entries are relative to the high-quality folder.

For on-the-fly still-image training with Windows data in WSL, `RealESRGANDataset` accepts a ZIP of the original encoded images. Choose **Store** when creating the archive, then set `io_backend: {type: zip}` and point `dataroot_gt` at the archive in the recipe's YAML editor. The trainer reads members directly from the Windows drive and verifies their CRCs. Ordinary image folders also work without preparation. Create the archive outside the source folder, with paths relative to the image root. Treat it as a snapshot for the duration of training. After changing the archive, reopen the dataset so all workers use the same version. Automatic discovery uses the same relative paths and ordering as a loose folder. Use a manifest to select specific files or to repeat them in a particular order.

#### Encrypted image archives

For `PairedImageDataset` or `RealESRGANDataset` training, choose **Recipe → Datasets** and set `io_backend.type` to `secure_archive`. Browse to a **7z Store + AES-256** or **ZIP Store + AES-256** file in `dataroot_gt`. Press **Start training** and enter a password for each locked archive in the confirmation dialog. These credentials last for the run and its data workers. For unattended queue launches or repeated runs, **Manage session passwords…** explicitly unlocks an archive for the GUI session. For an unencrypted 7z Store archive, set the backend to `7z`. Plain ZIP recipes continue to use `zip`.

For encrypted pairs, select one archive in `dataroot_gt` and leave `dataroot_lq` empty. Folder detection, relative-path pairing, `filename_tmpl` and optional GT-relative manifests work as for ordinary paired ZIPs. The trainer skips the decoded-image cache for encrypted pairs and uses opaque member IDs in sample paths.

The native 7-Zip reader returns the selected encoded image directly to the decoder in RAM. Each loader worker retains its archive handle and prefetches images. Store is suitable for already encoded PNG and JPEG files. For 7z, choose **Non-solid** under **Solid block size** (`-ms=off` in the 7-Zip CLI). Each shuffled read can then start at the selected file. Select **Encrypt file names** if filenames are sensitive. ZIP AES exposes its directory, including filenames.

ZIP AES supplies a per-member authentication tag. Standard 7z AES uses a CRC to detect corruption. For archive authentication, enter a SHA-256 digest obtained independently from the trusted archive creator. The GUI checks the entire file once during unlock and binds its password to that file version. This can take time for a large archive. Keep the dataset read-only while training.

The GUI checks that the host can store and share a disposable key before enabling password entry. A password entered at Start training goes into the job's private Linux keyring. Only the explicit session unlock stores a reusable credential in the GUI process's keyring. Each encrypted training run or VRAM test receives access only to the archives in its training split. Other GUI subprocesses inherit no archive passwords. Recipe YAML, invocation arguments and environment variables carry only the archive path or ordinary training settings. **Forget password** prevents new readers from unlocking the archive. Stop training to close readers that already have it open. After restarting the GUI service, enter the password at the next start or unlock the archive for the session before using Resume or the queue.

Encrypted training rejects image-writing OTF debug, MoA debug and training sample capture. The decoder and trainer still need plaintext in host memory and VRAM. Windows paging or hibernation, WSL swap and system crash dumps belong to the host's storage protection policy. Protect those volumes when plaintext on physical storage is a concern. Treat the training PC, its administrators, browser and accounts with GUI access as trusted.

For large still-image holdouts, `val.tile_mode: context` stitches tile interiors on the CPU. Select `val.tile_size` and `val.tile_overlap` in input pixels to control the window and its context. Imported NeoSR recipes with tiling enabled use this policy. A checkpoint evaluation records the tile settings with its scores.

When evaluating a model that predicts only Y or UV, choose where the other planes come from. The existing paired-validation default supplies them from the target. Set `val.complementary_planes: input_bicubic` to use the input for those planes and produce RGB with the same policy in validation, prediction and ONNX export.

The normal trainer CLI, YAML recipes and existing checkpoints remain available. Training assets and output files are local to this machine. With a Windows project selected, editable recipes and run outputs live on that drive. For traditional checkouts, the workbench stores recipes and managed run outputs with its service state under `$XDG_STATE_HOME/traiNNer-GUI` (by default `~/.local/state/traiNNer-GUI`) in a subdirectory for this checkout. To use a different location, supply `--state-dir` before the command. To recover a Windows project after reinstalling the backend, select the same folder in Windows setup and open its run in **Runs**. Resume from a complete numbered checkpoint. Keep referenced datasets and pretrained files available at the paths in the recipe. Stop training before moving a project or opening it through another backend. The training queue and analysis history belong to the Linux service. Closing the browser leaves training under its supervisor. Use Run controls to stop a training job.

In an active run, **Speed**, **Power**, **Temperature**, and **VRAM** refresh every five seconds. On Windows, **VRAM** shows the dedicated GPU memory in Task Manager. **Peak memory** shows the trainer’s peak allocations and reservations.

### Save or adjust an active experiment

In **Runs**, open a managed training run and choose **Save checkpoint**. Training continues. Wait for the saved iteration before using the numbered checkpoint. Repeated requests while a save is pending share that checkpoint.

To change batch size or learning rate, stop the run and choose **Resume with other settings…**. Enter the new per-device batch size or the base rate for the optimizer you want to change. Choose **Edit full recipe…** to change other options such as loss weights or validation frequency. The editor selects the latest complete checkpoint. **Resume from iteration …** applies your edits to the same run and keeps its history. To use a fresh optimizer, choose **Start new run from weights…** and review the new recipe before starting it. Plain **Resume** reuses the previous settings. The trainer preserves optimizer history and the schedule phase. For example, halving the base rate after a decay also halves the current rate and the remaining curve. Changing batch size changes which samples contribute to each update. The loader continues at the next sample when it can retain the epoch order. If automatic dataset enlargement changes that order, the trainer logs that it is restarting the saved epoch.

### Train RDUAL on video episodes

Choose the RDUAL starter recipe or open an existing RDUAL YAML. In **Datasets**, select the video folder, or choose specific episodes if the folder also contains extras. Use the MKV files directly, including on a Windows drive. Set the descale size and kernel for the source, check the video indexes, then prepare any missing or outdated indexes. Each episode gets a small JSON file in the adjacent `index` folder. For a fresh model or DUAL Light warm start, select a local NeuFlow v2 file under **Pretrained weights**, or leave the field empty to let the trainer locate and, if needed, download the default weights at startup. An RDUAL checkpoint with trained flow supplies its own weights. See the [RDUAL training guide](../RDUAL.md).

### Perceptual validation scores

For paired SDR RGB validation, add these entries alongside PSNR and SSIM in the recipe. Both score the full image by default and accept an optional pixel `crop_border`.

```yaml
val:
  metrics:
    butteraugli:
      type: calculate_butteraugli
    ssimulacra2:
      type: calculate_ssimulacra2
```

Butteraugli reports the largest perceptual difference at 80 nits. A perfect match scores 0. SSIMULACRA2 measures quality across six scales on sufficiently large images. A perfect match scores 100 and heavily distorted images can score below zero. Both use the same quantized RGB pixels as validation image export.

## Pausing training in the queue

Choose **Pause the queue** to save the active queued run at the next safe training update and keep its place. Once the checkpoint is saved and the trainer exits, the GPU is free. Choose **Resume the queue** to continue that run from the saved iteration, with the remaining entries in their original order.

## Train on a remote Linux server

From the server's interactive SSH shell, clone this repository and run `./trainner-gui remote` in the checkout. Sign in to Tailscale with the same personal account you use on your desktop and phone. Setup reuses a compatible training environment and an existing Tailscale login. On a fresh supported Ubuntu host it can prepare the runtime and start a private userspace Tailscale node. Open the printed **Desktop** link on your computer or **Phone** link on your phone. Both browsers control the same trainer and browse the server's files. Closing SSH or turning off the desktop leaves the trainer running while the server stays up. On the remote desktop, **Open on phone** shows a QR code for the same server.

The private link requires MagicDNS and HTTPS certificates in your tailnet, and an access rule allowing the selected Serve port (8732–8739). Use a user-owned Tailscale device on the server. Tagged or shared server identities do not meet the gateway’s owner check. When you finish the rental, run `./trainner-gui remote off` to close the private route and sign out a Tailscale node created by this checkout. An existing system Tailscale login stays available for its other services. End the rental through your provider to stop billing. [Tailscale HTTPS settings](https://tailscale.com/docs/how-to/set-up-https-certificates)

On an hourly rental, stage the dataset and pretrained weights on storage close to the GPU before starting the rental. Keep complete checkpoints, including training state, on persistent storage. Keep the checkout and its virtual environment on a reusable volume or image to save setup time on the next rental.

For managed Google Colab, Google requires a paid plan with a positive compute-unit balance to use SSH and a web UI as the primary interface. A managed runtime can still expire. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)

## Open on a phone with Tailscale

Open **traiNNer-GUI.exe** and choose **Open on phone** on the desktop. On your phone, connect Tailscale with the same account. Scan the QR code with your camera to open the workbench in Safari or Chrome, or use **Copy link**. You can bookmark the address. Keep the desktop workbench running while you use the phone.

If the PC is disconnected, connect Tailscale from the Windows system tray and leave the phone dialog open while it reconnects. If phone access was turned off for this workspace, enable it in the dialog. For a command-line status check, run `.\traiNNer-GUI.exe --phone-status` from the extracted Windows folder or `./trainner-gui tailscale status` in your Linux checkout.

The phone uses the PC's training service. Its file picker browses the trainer's folders, including mounted Windows drives. Tap a folder once to open it, then choose **Use this folder** to select it. For a checkpoint, tap the filename and confirm. You can also paste a Windows or WSL path and tap **Go**. Back returns to the folder you last visited, and Up opens the parent. The desktop browser continues to use its ordinary localhost URL.

- `./trainner-gui tailscale on` starts or retries phone access and prints its address. Use this after connecting Tailscale if it was offline at launch.
- `./trainner-gui tailscale off` closes phone access and remembers that choice. The desktop trainer keeps running.
- The regular checkout enables phone access automatically. For a separate `--state-dir`, enable phone access once from the desktop dialog or with `tailscale on`.

The PC needs a signed-in Tailscale installation, tailnet HTTPS enabled, and a tailnet access rule permitting the returned port. The integration uses a private foreground **Tailscale Serve** route and accepts the PC owner's Tailscale identity. The gateway closes when the Studio service exits. Existing Serve routes keep their ports. [Tailscale Serve documentation](https://tailscale.com/docs/features/tailscale-serve)

## Code and formats

- **Training and evaluation.** `train.py` and `test.py` use PyTorch networks, optimizer state and existing native kernels. Task providers can supply their own model factory, dataset, settings and metrics. See the [rewrite maintainer's guide](python_rewrite.md).
- **Native tools.** `native/studio/` contains the Windows launcher, dataset readers and inspectors, alignment measurement, scalar-history indexing, source fingerprints and weight comparison. [Dataset formats and selection](../../native/studio/data/README.md).
- **Local service.** `studio/` owns recipe editing, process supervision, queues, CPU analysis and the local HTTP API. [API](../../studio/API.md) · [Studies](../../studio/STUDIES.md) · [Curricula](../../studio/CURRICULA.md).
- **NeoSR interchange.** Importing a NeoSR training TOML produces an editable YAML recipe. Unmapped values stay in the draft for review before launch. [Original traiNNer documentation](https://trainner-redux.readthedocs.io/en/latest/index.html).

