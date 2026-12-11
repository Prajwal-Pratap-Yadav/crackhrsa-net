# Reproducing the experiments

## Scope and execution environment

The Phase-3 training and evaluation workflow was developed for Kaggle with persistent working storage. The recorded environment is:

- Python 3.13.16
- PyTorch 2.11.0+cu130 and CUDA 13.0
- Two NVIDIA Tesla T4 GPUs (one worker per GPU)
- Four CPU cores and 30 GB RAM
- timm 1.0.11 and albumentations 1.4.18

See `environment/system.json`, `environment/nvidia_smi.txt`, and `environment/pip_freeze.txt` for the captured machine/package state. The pinned `requirements.txt` is a concise dependency list; it is not a replacement for selecting a PyTorch build compatible with the runtime's CUDA driver.

## Required inputs

Attach the four benchmark datasets used by the study as Kaggle inputs:

- DeepCrack
- CRACK500
- CrackTree
- CFD (external evaluation)

The repository does not distribute the raw dataset images or trained checkpoint weights. Obtain each dataset from its authoritative source and comply with its license and access conditions. The `data/` directory stores split/crop indexes and reconstruction metadata, not the source photographs.

## Kaggle workflow

The execution notebook assumes the original persistent Kaggle workspace. In particular, the phase-3 scripts refer to `/kaggle/working/persist`, while data discovery begins under `/kaggle/input`.

1. Open the persistent Kaggle notebook/workspace used for the experiment and attach the required dataset inputs.
2. Configure the accelerator and persistence consistently with the recorded experiment: GPU T4 × 2, Internet enabled for required pretrained model downloads, and persistent Files storage.
3. Install or verify the dependencies in `requirements.txt`, selecting a PyTorch/torchvision wheel compatible with the runtime CUDA version. The full recorded package inventory is in `environment/pip_freeze.txt`.
4. Copy the phase-3 scripts into the persistent script location expected by the code:
   ```bash
   mkdir -p /kaggle/working/persist/scripts
   cp src/*.py /kaggle/working/persist/scripts/
   ```
5. Build the crop/index files from the attached datasets:
   ```bash
   python src/build_data.py
   ```
6. Open `notebooks/phase3_runall_notebook.ipynb` in the same persistent Kaggle notebook and follow its first markdown cell and safety checks. The intended operation is to run the notebook's phase-3 workflow, not to execute isolated cells from the archived historical notebook.

The notebook is designed for resumable, multi-session operation. Read its instructions before running it; the safety checks intentionally stop execution when the expected persistent state is absent.

## Running a single registered job

The source defines a job as a JSON specification under `configs/queue/jobs/`. For a single-job workflow in the prepared Kaggle environment, the documented commands are:

```bash
python src/train_v3.py --spec configs/queue/jobs/<job-id>.resolved.json
python src/eval_v3.py --spec configs/queue/jobs/<job-id>.resolved.json
```

Use the registered/resolved specification corresponding to the intended model, dataset, seed, and amendment. Do not edit a registered specification in place; record changes through the amendment process.

## Evaluation protocol

The phase-3 evaluation code selects operating points on validation data and freezes the selection record before reading test images. The primary summary uses the C1 checkpoint and T_R1 operating-point rule. The registered statistical plan specifies a photograph-level hierarchical bootstrap with 10,000 replicates and Holm correction for the primary family of contrasts. Secondary metrics, other operating-point rules, full-photograph inference, external evaluation, corruption tests, and ablations are stored separately.

The validation split is grouped by source photograph (20% of training crops). The data-building implementation explicitly ignores EXIF orientation while reading images to avoid image/mask misalignment in CRACK500 photographs.

## Checkpoints and artifacts

Checkpoint weights are not stored in Git. `checkpoints/checkpoints_manifest.csv` lists retained filenames, byte sizes, and SHA-256 hashes. The complete run-level logs and records are preserved in the original source bundle under `archives/`; the browsable repository exposes the generated aggregate tables under `results/`.

Use the manifest to verify any separately obtained checkpoint. A matching filename alone is not sufficient: compare the SHA-256 digest.

## Portability limitation

This repository has not been converted into a platform-independent package. The current experiment scripts rely on Kaggle-specific paths, the Kaggle notebook runtime, and its persistent filesystem. A local/other-cloud port requires a separately tested configuration and path refactor; it is not implied by the presence of `requirements.txt`.
