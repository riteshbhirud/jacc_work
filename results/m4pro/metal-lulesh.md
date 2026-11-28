backend: MetalBackend, Float32, Julia 1.12.3, 4 threads, Apple M4 Pro

## LULESH, Float32, 100 cycles

| elements per side | s | FOM (thousand zones/s) |
|---|---|---|
| 30 | 0.107 | 25168.0 |
| 60 | 0.167 | 129625.0 |
| 90 | 0.366 | 199268.0 |

## Share of time by stage, %

| stage | 30 | 60 | 90 |
|---|---|---|---|
| corner_forces | 16.7 | 23.5 | 24.7 |
| gather_forces | 12.7 | 16.0 | 17.3 |
| exchange_forces | 0.0 | 0.0 | 0.0 |
| move_nodes | 12.2 | 13.0 | 12.8 |
| kinematics | 11.8 | 10.9 | 11.1 |
| gradients | 11.8 | 9.2 | 11.3 |
| exchange_gradients | 0.0 | 0.0 | 0.0 |
| viscosity_eos | 11.4 | 11.2 | 12.0 |
| time_step | 23.5 | 16.2 | 10.9 |
