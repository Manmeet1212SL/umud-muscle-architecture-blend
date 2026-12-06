# Third-party code, models and data

This repository is GPL-3.0-only, except `src/umud_blend/n55.py` (Apache-2.0, as its source). It uses the following public material.

| What | Source | Licence | Used for |
|---|---|---|---|
| "UMUD geometry-first solution LB 0.215" and dataset `umud-solution-code-and-measurements` | Gaddam ShivaTeja, Kaggle | GPL-3.0-only | 59% of the blend (public member); trainers copied unchanged to `public_member/kernels`; five scanner constants in `src/umud_blend/cli.py` |
| "[Ans. is simple] physical scale + U-Net geometry" | watehell, Kaggle | Apache-2.0 (stated on the notebook page, checked 5 Dec 2026) | scale reading, segment geometry, member `watehell` |
| `umud-r34-unet-weights` | watehell, Kaggle | CC BY-NC-SA 4.0 (dataset page, checked 5 Dec 2026; derived from the competition data) | network pair `ref`; downloaded by the user, not redistributed here |
| "UMUD two U-Nets + texture angle" | Mawra Musawar, Kaggle | Apache-2.0 (stated on the notebook page, checked 5 Dec 2026) | texture angle, MT/sin(PA) term, member `mawra` (`src/umud_blend/mawra_dual.py`, run on `ref` and on the prvsiyan ensemble) |
| "trying some stuff with ultrasound geometry", version 12 (scriptVersionId 366298975) | prvsiyan, Kaggle | Apache-2.0 | the N55 records (same geometry as `watehell`, run per model set) |
| `n55_replay.py`: bounded depth fit, `measure_head` | Auric Lee (adaptation of the prvsiyan notebook) | Apache-2.0 | copied verbatim into `src/umud_blend/n55.py` |
| `umud-r34-5fold-unet-weights` | prvsiyan, Kaggle | CC BY-NC 4.0 | the five N55 fold heads and the second set of member `mawra` (`WEIGHTS/prvsiyan`); downloaded by the user, not redistributed here |
| segmentation-models-pytorch, timm, PyTorch, OpenCV, RapidOCR, NumPy, pandas, SciPy | PyPI | MIT / Apache-2.0 / BSD | libraries |
| Competition images and masks | UMUD Challenge | CC BY-NC-SA 4.0 | training our 20 networks; not redistributed |
| OSF benchmark `xbawc` | UMUD | CC BY 4.0 | validation; used by the public member's own calibration |

Two further public notebooks, easonyanyan "LB 0.374" and dreaddevelopment "Vera LB 0.45134", had their predictions in
the submitted file. Member `eason` (`src/umud_blend/eason.py`) follows the geometry described in easonyanyan's public notebook
(PCA fascicle orientation, inner-border thickness and length) with watehell's networks; it is rewritten, uses none of his
tables and was not fitted to them. The notebook "[LB 0.374] Geometry Over Masks pipeline" is Apache-2.0 (checked 5 Dec 2026). dreaddevelopment's notebook holds a pasted table and no method, so it is **not** in this
repository. See README, "Difference from the submitted file".

## Our own weights

`WEIGHTS/r34` and `WEIGHTS/eff` (20 files, from the notebooks in `training/`) are published with this repository
(GitHub release `weights-v1`). They are trained on the competition data (CC BY-NC-SA), so they are released under
CC BY-NC-SA 4.0 as derivatives of that data; the code that loads them stays GPL-3.0-only. The code does not require these particular
weights: any compatible networks can be placed in the same folders.

## Licence position on the non-commercial weights

Rule 3.6.c asks for open-source code under an OSI-approved licence that does not limit commercial use of "such code or
model containing or depending on such code". The code here is GPL-3.0 or Apache-2.0 throughout. The two third-party
weight sets are data files, not code: `ref` is CC BY-NC-SA 4.0 and `prvsiyan` is CC BY-NC 4.0. Rule 2.6.b allows
external models that are public, free and reasonably accessible, which both are. All networks in this repository,
including our own, are trained on the competition data, which the rules license as CC BY-NC-SA (Data Access and Use).
We use the weights without redistributing them. Whether that satisfies 3.6.c for the sponsor is the sponsor's decision;
rule 3.9.b allows a remediation period for licence conflicts, and replacing `ref` and `prvsiyan` with networks trained by
us on the competition data would be a possible remedy.
