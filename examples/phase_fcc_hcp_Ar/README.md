# Compare FCC and HCP argon

Use the embedded thermal free-energy tables at 0, 20 and 40 K. Minimize F + PV and compare Gibbs energy per atom. The FCC input uses one atom and HCP uses two. No QHA rerun is needed.

## Run

From the checkout root, copy the inputs to a fresh directory. 
The final command executes the calculation.

```sh
work=$(mktemp -d)
cp -R examples/phase_fcc_hcp_Ar/. "$work/"
cd "$work"
canvas --run phase.json --validate-only
canvas --run phase.json
```

## Interpret and check

Read Ar_phase.json. At 0 K and zero pressure the HCP energy lies about 1.35722e-5 eV/atom above FCC. Check this by subtracting gibbs_ev_atom values. Verify that each fitted minimum is inside the sampled volume range. The small gap alone does not establish a phase boundary. fcc.json and hcp.json are separate QHA inputs. Keep the tutorial_calls sibling directory when using them.

Keep generated files outside the input directory. See the
verification record (local archive `benchmark/c21-c32/batch1/report.md`) for the
execution scope and compare interfaces in the
five-route ledger (local archive `benchmark/five_routes/verification/wsl2/acceptance.md`).
