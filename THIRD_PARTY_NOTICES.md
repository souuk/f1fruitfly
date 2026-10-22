# Biological data and upstream model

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
