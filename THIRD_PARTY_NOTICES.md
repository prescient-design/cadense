# Third-party notices

Cadense includes code derived from scientific software. The original source headers and notices apply to those components. Upstream license texts are included under `src/cadense/licenses/` in the source tree and `cadense/licenses/` in the wheel.

| Component in Cadense | Source credited in the implementation |
| --- | --- |
| Structure parsing, residue constants, tensor utilities and losses | [OpenFold and AlphaFold](https://github.com/aqlaboratory/openfold), [Ligo AlphaFold3 loss](https://github.com/Ligo-Biosciences/AlphaFold3/blob/797e9bfbde3d4ec6e2fd7ab6559d0eb55829a6f9/src/utils/loss.py) |
| EMA and checkpoint callbacks | [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) |
| Scatter softmax and radius utilities | [PyTorch Scatter](https://github.com/rusty1s/pytorch_scatter), [PyTorch Cluster](https://github.com/rusty1s/pytorch_cluster) |
| Geometry and rotation conversions | [FrameDiff](https://github.com/jasonkyuyim/se3_diffusion), [PyTorch3D](https://github.com/facebookresearch/pytorch3d), [DiffDock](https://github.com/gcorso/DiffDock) |
| Autocorrelation | [Pyro](https://github.com/pyro-ppl/pyro), [Stan Math](https://github.com/stan-dev/math) |
| Utility and equivariant layers | [Graphein](https://github.com/a-r-j/graphein), [PyTorch Forecasting](https://github.com/sktime/pytorch-forecasting), [NequIP](https://github.com/mir-group/nequip), [MACE](https://github.com/ACEsuit/mace), [MACE-layer](https://github.com/ACEsuit/mace-layer) |
| Chandrupatla root finder used to sample rotation angles | PyTorch port of SciPy v1.15.3, distributed under BSD-3-Clause with the notice in `cadense/licenses/SciPy.license`. [SciPy implementation](https://github.com/scipy/scipy/blob/v1.15.3/scipy/optimize/_chandrupatla.py) · [SciPy license](https://github.com/scipy/scipy/blob/v1.15.3/LICENSE.txt) |

The file `cadense/extern/openfold/resources/stereo_chemical_props.txt` is an unmodified copy of OpenStructure's stereochemical table. OpenFold pins revision `7102c63615b64735c4941278d92b554ec94415f8`. The file's SHA-256 is `24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451`. [OpenFold installer](https://github.com/aqlaboratory/openfold/blob/100a309e016b09a48f1298e8b2e6daccd932741f/scripts/install_third_party_dependencies.sh#L3-L5) · [OpenStructure table at that revision](https://github.com/dualword/openstructure/blob/7102c63615b64735c4941278d92b554ec94415f8/modules/mol/alg/src/stereo_chemical_props.txt)

The table retains its OpenStructure license. OpenStructure publishes the project under LGPL version 3. Debian's copyright inventory covers this file under LGPL-3.0-or-later and credits the IPLT authors (2003–2010) and the OpenStructure authors (2008–2020). The LGPL and GPL version 3 texts accompany the table in `cadense/licenses/`. [Upstream license](https://openstructure.org/install/#license) · [Debian copyright inventory](https://sources.debian.org/src/openstructure/2.3.1-9/debian/copyright/)

The tests include compressed coordinate records for PDB entries 1S78 and 7K7R. The pertuzumab example takes the variable-domain sequences from chains D and C of 1S78. [1S78](https://www.rcsb.org/structure/1S78), [7K7R](https://www.rcsb.org/structure/7K7R), [wwPDB data usage](https://www.wwpdb.org/about/usage-policies)

The frozen ESM-2 language model is retrieved from its upstream repository at the revision recorded with each run. It is distributed independently of the Cadense weights. [ESM-2 model and license](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c)
