"""Unused string metadata among the run-fixed data does not block jax.jit (RK 0.1.660)."""
import sys, importlib
import jax
import numpy as np
sys.dont_write_bytecode = True
jax.config.update('jax_enable_x64', True)
sys.path.insert(0, sys.argv[1])
cases = 0
for name in ('direct', 'branched', 'counted'):
    m = importlib.import_module(name)
    for weights in ([3.,4.], [1.,2.,3.]):
        for flag in (True, False):
            for count in (0,3):
                values = {'x': np.array([1.,2.]), 'data': {'weights':np.array(weights),
                    'labels':['changed']*len(weights)}, 'flag':flag, 'count':count}
                prepared = m.prepare_data(*(values[k] for k in m.DATA))
                for control in (1.5,-2.):
                    def value(x, c):
                        current = {**values, 'x':x, 'control':c}
                        return m.transition(*(current[k] for k in m.INPUTS), **prepared)[0]
                    coefficient = count if name == 'counted' else (-1 if name == 'branched' and not flag else 1)
                    if name == 'counted':
                        # The retained count is a runtime loop bound, so use
                        # forward-mode differentiation for this case.
                        result = jax.jit(value)(values['x'], control)
                        gx, gc = jax.jit(jax.jacfwd(value, argnums=(0,1)))(values['x'], control)
                    else:
                        result, (gx, gc) = jax.jit(jax.value_and_grad(value, argnums=(0,1)))(values['x'], control)
                    np.testing.assert_array_equal(result, 5 + sum(weights) + coefficient*control)
                    np.testing.assert_array_equal(gx, [2.,4.])
                    np.testing.assert_array_equal(gc, coefficient)
                    cases += 1
print(f'Unused string metadata: {cases} JIT value/gradient cases passed')
