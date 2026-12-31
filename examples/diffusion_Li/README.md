# diffusion_Li

A synthetic 10 Å cubic network with six directions and equal 0.25 eV
barriers. Each input row supplies both directions. A single Li tracer
starts on site 1. The network JSON stores 100 events and unwrapped jump
increments in Å, with cumulative times in seconds. This short deterministic
replay checks event identity only. It cannot determine Li conductivity.

From a writable copy use one of the equivalent commands below. Use a
separate copy for each route to keep the output files independent.

```sh
python run.py
canvas task.in
canvas --run task.json
```

The repository verifier doc/reaction-dynamics/routes.py also exercises
direct CLI flags and MCP in separate directories.
