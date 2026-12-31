# MACE energy network

Adapted from the installed ACEsuit/mace 0.3.16 distribution, under its
[MIT license](LICENSE.md). Original author headers are retained. The
subset includes MACE and ScaleShiftMACE, their interactions, readouts,
radial functions, tensor products, scatter sums and derivative routines.
The local namespace permits loading trusted eager files through a scoped
pickle class mapping. TorchScript archives are read directly.

CANVAS supplies the graph, species table, trainer and inference adapter.
The eager path always enables position derivatives. No Dynamo registration,
calculator, dataset library, dipole model or upstream trainer is required.
Constructors for optional short-range terms use CANVAS radii. Restored
checkpoints retain stored radii. See the [potential guide](../../README.md)
and comparison report (local archive `benchmark/mace_native/README.md`).

## Field inference

The local MACEField class restores the learned field tensor products and
linear maps of compatible [MACE-Field](https://github.com/mdi-group/mace-field)
checkpoints. A uniform Cartesian field is broadcast to the nodes of one
periodic cell. Electric derivatives are evaluated by the
[field adapter](../mace_field.py) outside the shared energy network.
Reference comparisons (local archive `benchmark/ferroelectricity/README.md`)
use a separate official calculator. The field class is a restoration
target for inference only.
