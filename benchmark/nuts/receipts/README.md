# NUTS timing receipts

Each JSON file contains all nine measured batches. The CPU JAX pairs ran in separate fresh processes on the same pinned logical CPU within each pair, on a shared AMD Ryzen 9 9950X host. The intervals in the summary describe variation across seeds on this machine.

| Files | RKM source revision | Emitted diagonal Float64 module SHA-256 |
| --- | --- | --- |
| `early/{blackjax,candidate-jax}-cpu.json` | `a033cc8c58b39c8c28b60083baf780fca70fc5e3` | `7ebbf91d4028ad26b739e8dddf3828acf21f399d75beeab7d27e34ca790a7b85` |
| `{blackjax,candidate-jax}-cpu.json` | `89081302457a794cdf252af906f0ff2c3ce5b25d` | `cc13d08889bc0e10838df39dab82c67a1e2b0e1e755b26b90bce28ba6e59b282` |

`julia-references.json` compares the two native reference samplers on the three targets. The panel receipt includes its package versions and export digest.
