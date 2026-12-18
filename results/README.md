# Results

Numbers of the paper. LaDrive rows: mean ± sample std over 3 training seeds (navhard: each seed first averaged over
3 evaluation runs); LaDrive+ is a single training run (navhard: std over 3 evaluation runs). All LaDrive models use
one front camera and no annotations. † in the "Annot." column: planning-score supervision; ✓: perception
labels. Rows in *italics* use annotations or several cameras.

Reproduce the NAVSIM numbers with [docs/eval_navsim.md](../docs/eval_navsim.md) and the HUGSIM numbers with
[docs/eval_hugsim.md](../docs/eval_hugsim.md). The Odyssey and AlpaSim evaluation code will be added to this repository.

## NAVSIM

PDMS and sub-scores on navtest (v1 devkit), EPDMS on navtest and two-stage EPDMS on navhard (v2 devkit).
Best among the annotation-free single-camera methods in bold.

| Method | Annot. | Input | NC | DAC | EP | TTC | C | PDMS | EPDMS navtest | EPDMS navhard |
|---|---|---|---|---|---|---|---|---|---|---|
| *TransFuser-K1* | ✓ | 1 cam | 98.3 | 96.6 | 81.2 | 95.2 | 100 | 87.9 | | 34.9 ± 0.4 |
| *DiffusionDrive* | ✓ | 3 cam + L | 98.2 | 96.2 | 82.2 | 94.7 | 100 | 88.1 | 88.2 | |
| *SimWAM + RL* | † | 1 cam | 98.5 | 99.1 | 86.5 | 96.1 | 99.8 | 91.9 | | |
| *DrivoR* | † | 4 cam | 98.9 | 98.3 | 89.1 | 96.2 | 100 | 93.1 | | 48.3 |
| *Drive-JEPA (ViT-L)* | † | 1 cam | 99.1 | 98.2 | 91.4 | 96.2 | 99.9 | 93.7 | 87.8 | |
| *RAP* | ✓ | 4 cam | 99.1 | 98.9 | 90.3 | 96.7 | 100 | 93.8 | | 36.9 |
| *WA-JEPA* | | 4 cam | 99.5 | 98.3 | 85.0 | 97.7 | 100 | 91.8 | 91.7 | 36.2 ± 2.6 |
| Drive-JEPA (perception-free) | | 1 cam | 98.7 | 96.2 | 82.9 | 95.5 | **100** | 89.0 | | |
| DriveLaW | | 1 cam | 99.0 | 97.1 | 81.3 | 96.7 | **100** | 89.1 | 88.6 | 30.6 |
| SimWAM | | 1 cam | 98.6 | 98.0 | 84.0 | 95.8 | – | 90.3 | 90.2 | **37.6** |
| ReWorld | | 1 cam | 99.1 | **98.2** | 82.0 | **97.7** | 99.8 | 90.4 | | |
| EponaV2 | | 1 cam | 98.6 | 97.9 | **84.8** | 95.7 | **100** | 90.4 | 88.9 | 36.1 |
| SUV | | 1 cam | 99.1 | 97.8 | 84.6 | 96.7 | **100** | 90.8 | 91.0 | 36.9 |
| UNIVERSE | | 1 cam | – | – | – | – | – | 91.0 | | |
| **LaDrive (DINOv2-B)** | | 1 cam | 99.2 ± 0.1 | 98.0 ± 0.1 | 84.4 ± 0.2 | 97.2 ± 0.1 | **100** | 91.1 ± 0.1 | 91.3 ± 0.1 | 37.4 ± 0.3 |
| **LaDrive (V-JEPA 2.1-L)** | | 1 cam | **99.3 ± 0.0** | 98.0 ± 0.1 | 84.6 ± 0.2 | 97.0 ± 0.1 | **100** | 91.1 ± 0.1 | 91.3 ± 0.1 | 37.0 ± 1.5 |
| **LaDrive+ (V-JEPA 2.1-L)** | | 1 cam | **99.3** | 98.1 | 84.6 | 97.4 | **100** | **91.3** | **91.4** | 36.0 ± 0.2 |

Prior results are from the original papers and EponaV2; WA-JEPA's navhard is reproduced with its released checkpoint
(3 sampling seeds). TransFuser-K1 results are from py123d_garage.

## Closed loop

HUGSIM (HD-Score and route completion RC, %), Odyssey (RouteDS with non-reactive "nr" and reactive "r" traffic), and
AlpaSim on its nuPlan and Physical AI (PAI) tracks (scene score and km per at-fault incident). Higher is better.
HUGSIM and the PAI track contain scenes from other datasets, so the models trained on NAVSIM only are zero-shot there;
LaDrive+ is trained on PhysicalAI-AV (in-domain on PAI).

| Method | Annot. | Cams | HUGSIM HD | HUGSIM RC | Odyssey nr | Odyssey r | AlpaSim nuPlan score | km/infr. | AlpaSim PAI score | km/infr. |
|---|---|---|---|---|---|---|---|---|---|---|
| *VAD* | ✓ | 4 | 13.9 | 30.1 | | | | | | |
| *LTF* | ✓ | 3 | 23.1 | 38.0 | 16.2 | 16.3 | 88.4 | 0.43 | 38.8 | 0.41 |
| *UniAD* | ✓ | 4 | 31.2 | 43.8 | | | | | | |
| *DrivoR* | † | 4 | 32.5 | 47.2 | 20.6 | 25.5 | 91.0 | 0.63 | 50.4 | 0.68 |
| *DiffusionDrive* | ✓ | 3 | | | 25.6 | 24.2 | 87.8 | 0.43 | 40.3 | 0.49 |
| *SafeDrive* | ✓ | – | | | 27.5 | 30.4 | | | | |
| *ReCogDrive* | ✓ | 3 | | | 15.4 | 20.3 | | | | |
| *SimScale LTF* | ✓ | – | | | | | 86.3 | 0.32 | | |
| *SimScale GTRS-Dense* | † | – | | | | | 88.5 | 0.35 | 52.9 | 0.66 |
| *SimScale DiffusionDrive* | ✓ | – | | | | | 83.4 | 0.25 | | |
| *Alpamayo 1* | ✓ | 4 | | | | | | | 56.0 | 0.96 |
| *Alpamayo 1.5* | ✓ | 4 | | | | | | | 55.3 | 0.94 |
| *TransFuser-K1* | ✓ | 1 | | | | | 89.6 | 0.63 | 64.2 | 1.28 |
| *WA-JEPA (reported)* | | 4 | 44.6 | 56.9 | | | | | | |
| *WA-JEPA (reproduced, 4 steps)* | | 4 | 44.7 | 56.1 | 30.9 | 35.6 | 89.7 | 0.50 | 34.4 | 0.31 |
| **LaDrive (DINOv2-B)** | | 1 | 48.5 ± 0.9 | 58.3 ± 1.1 | 36.2 ± 2.7 | 40.0 ± 1.8 | 92.7 ± 0.3 | 0.56 ± 0.02 | 47.8 ± 1.8 | 0.67 ± 0.04 |
| **LaDrive (V-JEPA 2.1-L)** | | 1 | 48.6 ± 1.2 | 58.0 ± 1.0 | 38.9 ± 1.4 | 40.7 ± 2.8 | 94.4 ± 0.2 | 0.85 ± 0.11 | 52.4 ± 1.0 | 0.62 ± 0.05 |
| **LaDrive+ (V-JEPA 2.1-L)** | | 1 | 54.3 | 63.1 | 39.8 | 42.1 | 94.5 | 0.71 | 61.8 | 0.71 |

HUGSIM prior results are rescored under a common protocol (from the WA-JEPA report); Odyssey prior results are from the
Odyssey paper; entries marked "reproduced" use the released checkpoint under our protocol. The simulators' numbers
depend on their version and controller, so only compare rows that share the protocol described in the paper.

## Videos

Closed-loop rollouts of LaDrive are on the project page; short previews are in the [main README](../README.md).
