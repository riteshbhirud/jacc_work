backend: ThreadsBackend, Float64, Julia 1.12.3, 10 threads, Apple M4 Pro

## LULESH, Float64, 100 cycles

| elements per side | s | FOM (thousand zones/s) |
|---|---|---|
| 30 | 0.085 | 31815.0 |
| 60 | 0.745 | 29004.0 |
| 90 | 2.561 | 28463.0 |

## Share of time by stage, %

| stage | 30 | 60 | 90 |
|---|---|---|---|
| corner_forces | 44.6 | 44.4 | 44.1 |
| gather_forces | 2.6 | 4.6 | 5.5 |
| exchange_forces | 0.0 | 0.0 | 0.0 |
| move_nodes | 6.4 | 5.4 | 5.5 |
| kinematics | 22.1 | 21.6 | 21.4 |
| gradients | 13.1 | 12.6 | 12.4 |
| exchange_gradients | 0.0 | 0.0 | 0.0 |
| viscosity_eos | 10.5 | 10.9 | 10.7 |
| time_step | 0.8 | 0.5 | 0.5 |
