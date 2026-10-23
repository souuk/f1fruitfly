# Third-party data and upstream models

## Shanghai geometry and reference racing line

The bundled `shanghai-tum.csv` and `shanghai-tum-raceline.csv` are unmodified data files from
[TUMFTM/racetrack-database](https://github.com/TUMFTM/racetrack-database), revision
`e59595d1f3573b30d1ded6a08984935b957688e0`, maintained by Alexander Heilmeier and the Technical
University of Munich, Institute of Automotive Technology. The satellite-width extraction was
developed by Andressa de Paula Suiti. The upstream README is preserved under
`docs/references/tum-racetrack-README.md`. Source data and its reference race line have varying
accuracy and are not a survey or team telemetry.

Upstream declares GNU LGPL version 3. The LGPL-3.0 and GPL-3.0 texts ship in
`flydriver/assets/licenses/`. The centerline originates from © OpenStreetMap contributors,
available under the [Open Database License](https://www.openstreetmap.org/copyright); the
ODbL-1.0 text is included in the same directory. Data remains separately licensed from the
project's Python code. Source CSV files and their modifications must retain applicable notices.

At runtime the centerline is translated and uniformly scaled by about 1.001056 to the official
5451 m distance. Source right/left widths remain in meters. The teacher projects the reference
race line into those road coordinates, adds clearance, and measures subsequent line/speed
experiments. The distributed raw source CSV files are unchanged.

## Biological data and upstream model

### Spatial annotations

`flywire783-atlas.json` contains a derived subset of the FlyWire 783 annotation table
from [flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations),
revision `a83b2776d60d5764cef36b927f5f9679c16c47a2`,
`supplemental_files/Supplemental_file1_neuron_annotations.tsv`.
Credit: Philipp Schlegel and collaborators, *Whole-brain annotation and multi-connectome
cell typing of Drosophila*, Nature (2024), https://doi.org/10.1038/s41586-024-07686-5,
with subsequent annotation updates documented by the upstream repository.

The extraction preserves cell IDs, cell types, predicted transmitter labels and physical
locations for the controller's 256 neurons. Source 4 x 4 x 40 nm voxel coordinates are
converted to micrometers. There are 251 soma locations and five anchor fallbacks. The
additional 2,200 sampled real somata provide static anatomical context; they are not
simulated neurons. Straight connection lines illustrate graph edges, not reconstructed
axon/dendrite morphology. `scripts/prepare_brain_atlas.py` records the pinned source,
checks its SHA-256 and reproduces the bundled extraction offline. The graph identity and
controller weights are unchanged by these display annotations.

### Connectivity

Connectivity and neuron identities are taken from the public FlyWire version 783 files
distributed with Philip Shiu and Nico Spiller's Drosophila brain model:

- Repository: https://github.com/philshiu/Drosophila_brain_model
- Pinned revision: `91bdd1e7dcf193f3e7ca5a8933497fcef63b7960`
- Files: `Completeness_783.csv`, `Connectivity_783.parquet`
- Paper: Shiu et al., *A Drosophila computational brain model reveals sensorimotor processing*,
  Nature (2024), https://doi.org/10.1038/s41586-024-07763-9
- FlyWire connectome: Dorkenwald et al., *Neuronal wiring diagram of an adult brain*,
  Nature (2024), https://doi.org/10.1038/s41586-024-07558-y

The signed connection strengths follow the upstream model's
`Excitatory x Connectivity` column. The sign incorporates upstream neurotransmitter-based
modeling assumptions; connectivity alone does not establish synaptic physiology.
Our graph extraction and continuous neural dynamics are engineering simplifications.
The selected neurons are a reproducible connected subset, not a claimed biological driving circuit.

The upstream repository includes the following license:

```text
MIT License

Copyright (c) 2023 Philip Shiu and Nico Spiller

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
