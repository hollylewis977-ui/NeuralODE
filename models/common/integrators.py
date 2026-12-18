# Heun 二阶积分单步；Pure ODE 的可选积分器和快速推理都用它。
"""Differentiable fixed-step integrators for the joint future state."""


def heun_step(function, state, dt):
    first = function(state)
    second = function(state + dt * first)
    return state + (dt / 2) * (first + second)
