# neb_graphene_vacancy

Install the MACE backend and put mace-mh-1.model in the project models
folder. Preserve the relative directory layout. The omat_pbe fixture uses
three intermediate images and a fixed cell. Only the last atom is mobile.
The constrained climbing-image barrier is 2.6300688181 eV (ASE comparison
tolerance 0.0001 eV). This small periodic cell deliberately omits host
relaxation. It does not predict the dilute-limit experimental activation
energy. See doc/reaction-dynamics/FINAL_REPORT.md for comparisons.

Run one of the equivalent commands in a fresh writable copy of this directory.

```sh
canvas task.in
canvas --run task.json
python run.py
```
