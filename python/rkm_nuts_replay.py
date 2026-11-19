"""Injected one-transition randomness shared by the reactive NUTS targets."""


def momentum_and_tree(key, position, inverse_mass):
    return key[0], key


def doubling(key, depth0):
    _, directions, leaf_uniforms, doubling_uniforms = key
    return directions[depth0], (leaf_uniforms, 1 << depth0), doubling_uniforms[depth0]


def choose_leaf(subtree_key, leaf0, probability):
    uniforms, first = subtree_key
    return uniforms[first - 1 + leaf0] < probability


def choose_doubling(choice_key, probability):
    return choice_key < probability
