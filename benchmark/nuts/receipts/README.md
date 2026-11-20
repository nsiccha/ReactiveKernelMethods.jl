# NUTS timing receipts

Each JSON file contains all nine measured batches. The CPU runs used a shared AMD Ryzen 9 9950X host. Each JAX pair used a single pinned logical CPU. The intervals in the summary describe variation across seeds on this machine.

| Files | RKM source revision | Emitted diagonal Float64 module SHA-256 |
| --- | --- | --- |
| `early/{blackjax,candidate-jax}-cpu.json` | `a033cc8c58b39c8c28b60083baf780fca70fc5e3` | `7ebbf91d4028ad26b739e8dddf3828acf21f399d75beeab7d27e34ca790a7b85` |
| `{blackjax,candidate-jax}-cpu.json` | `89081302457a794cdf252af906f0ff2c3ce5b25d` | `cc13d08889bc0e10838df39dab82c67a1e2b0e1e755b26b90bce28ba6e59b282` |
| `indexed/{blackjax,candidate-jax}-cpu.json` | `3d2d8e56151ffc5e9bf6069305b43c4fe389802d` | `ea06a62c026218e59883a5a53319cd71a9f97d4ed3cb8767e77a445226ad882c` |

`julia-references.json` compares the two native reference samplers on the three targets. The panel receipt includes its package versions and export digest.

`early/julia-621762a.json` is the three-arm native comparison before indexed storage and caller-side allocation changes. It used RKM `621762a6739670ca68fd71469245eaa37067800e` with ReactiveKernels 0.1.332 at `660b37e2918e9b522dd38f2b5c02379e76e2d97e`. These first Julia runs carried the shared heap between arms, including outstanding garbage from setup.
