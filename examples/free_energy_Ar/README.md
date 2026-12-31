# Free energy from two Ar umbrella windows

Run `canvas --run task.json` in this directory. The samples were generated
with the Lennard–Jones Ar geometry and seeded 30 K protocol in
`examples/atomistic/umbrella/task.json`. Each entry contains 240 saved distances.
The CLI reads these distances and reconstructs the umbrella histogram.
Check `ar_free_energy.json` and the overlap of the two windows. Short
windows illustrate the estimator and need longer sampling for production use.

To regenerate the sampled distances, run `canvas task.in` from a copy of
`examples/atomistic/umbrella/`. Copy the `windows` object from the resulting
`sample_atomistic.json` into the free-energy request and retain the recorded
temperature and bin edges.
