# Frozen two-mode scans

Run **canvas --run task.json** in the [Ar pair example](../../examples/mode_coupling_Ar/).
From Python use **run_mode_coupling(parent, potential, params)**. The
**modes_file** JSON stores the ordered elements, integer primitive-to-common-cell
matrix, and two modes. For each supply primitive reciprocal **q_frac**,
**irrep**, **phase**, and a real [atom,3] **eigenvector** in the full
common cell. Label unknown representations explicitly. The two mass-weighted
vectors must be orthonormal and orthogonal to rigid translations. Each
Cartesian shift is $Qe/\sqrt{m}$ for Q in Å√amu and m in amu.

**mode_amplitudes** is an increasing symmetric list with zero and at least
two positive magnitudes. Each grid uses frozen displacements at one optional
symmetric engineering **strains** matrix in the modes file, default zero.
The suffix **_mode_coupling.json** stores energy changes per common cell
in eV and generalized forces in eV/(Å√amu). Only set
**independent_sign_symmetry** to true when both signs are independent
symmetries at every strain. The conditional model is
$a_1 Q_1^2+b_1 Q_1^4+a_2 Q_2^2+b_2 Q_2^4+c_{12}Q_1^2Q_2^2$.
Inspect the sign residual and four withheld corner energies and forces.
Comparing coefficients across strains gives their strain dependence.
No inference of selection rules or relaxed orthogonal coordinates is made.

For **distorted_structure**, align the origin, order, orientation and
periodic images first. The input must be a small distortion representable
by closest images. The projection removes homogeneous strain and mass-center
translation. At zero strain the energy partition compares single and joint
modes with the full internal displacement in the parent cell. Coupling is
joint minus both singles. The remainder contains all unprojected motion and
its interactions. See independent checks (external reference `src/tests/test_mode_coupling.py`).

## Figures

The shared plot configuration controls the output format, style and layout.
Run with `--result-file receipt.json` to retain the scientific arrays for
replay. With the default split layout, each property has its own file.
Disable automatic output using `auto_plot = false` in the plot section.

Call `strain_coupling(result["scans"])` on the central scan with pairs of
equal and opposite small strains. The derivative uses unit Frobenius strain
directions and the same mass-normalized mode pair throughout. Supply verified
independent sign symmetries before fitting the five even terms.
