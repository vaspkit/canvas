# Ar vacancy unfolding

Run `canvas --run workflow.json` from this directory. The LJ test reconstructs
image-resolved IFC2 from a 2×2×2 repeat of the seven-atom defective motif.
The unfolding node uses the one-atom fcc Ar primitive as an independent
reference. Check `unfold_phonon_ebs.dat` and `unfold_phonon_unfolded_dos.dat`
under the unfold node's work directory. The integrated weight is 2.625 modes
per reference primitive cell, or 3 × 7/8. The small fixture tests the
unfolding and its normalization. Its structure was not relaxed.
