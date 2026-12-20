"""Long short-term memory (LSTM) cell implemented from scratch.

The cell implements the classic gate equations

    f = sigmoid(W_f [x, h] + b_f)      forget gate
    i = sigmoid(W_i [x, h] + b_i)      input gate
    g = tanh   (W_g [x, h] + b_g)      candidate values
    o = sigmoid(W_o [x, h] + b_o)      output gate
    c = f * c_prev + i * g              cell state (the memory highway)
    h = o * tanh(c)                    hidden state

The recurrent weights are fixed (a reservoir-style cell with a positive
forget-gate bias so memory persists), and a linear readout on top of h
is trained in closed form with ridge regression.  Two demos run:

1. Next-step prediction of a sine wave (RMSE vs a persistence baseline).
2. Delayed copy: an impulse value must be recalled after a long lag,
   which only works if the forget gate keeps the cell state alive.

Standard library only; gate activations are printed for inspection.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Vector = list[float]
Matrix = list[list[float]]


def sigmoid(value: float) -> float:
    """Numerically stable logistic sigmoid."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_v = math.exp(value)
    return exp_v / (1.0 + exp_v)


@dataclass
class GateActivations:
    """Gate values from one LSTM step, kept for printing/inspection."""
    forget: Vector
    input_gate: Vector
    candidate: Vector
    output_gate: Vector


class LSTMCell:
    """A single LSTM cell with explicit forget/input/output gates."""

    def __init__(self, input_dim: int, hidden_dim: int,
                 seed: int = 5) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        rng = random.Random(seed)
        fan_in = input_dim + hidden_dim
        scale = 1.0 / math.sqrt(fan_in)

        def weights() -> Matrix:
            return [[rng.gauss(0.0, scale) for _ in range(fan_in)]
                    for _ in range(hidden_dim)]

        self.w_forget = weights()
        self.w_input = weights()
        self.w_candidate = weights()
        self.w_output = weights()
        # Forget bias +1.5: start out remembering, a standard trick that
        # keeps gradients (and here, stored values) alive over long lags.
        self.b_forget: Vector = [1.5] * hidden_dim
        self.b_input: Vector = [0.0] * hidden_dim
        self.b_candidate: Vector = [0.0] * hidden_dim
        self.b_output: Vector = [0.5] * hidden_dim

    @staticmethod
    def _affine(weights: Matrix, bias: Vector, joined: Vector) -> Vector:
        return [sum(w * v for w, v in zip(row, joined)) + b
                for row, b in zip(weights, bias)]

    def step(self, x: Vector, h: Vector, c: Vector
             ) -> tuple[Vector, Vector, GateActivations]:
        """Advance one time step; returns (h_new, c_new, gates)."""
        joined = list(x) + list(h)
        forget = [sigmoid(v) for v in
                  self._affine(self.w_forget, self.b_forget, joined)]
        input_gate = [sigmoid(v) for v in
                      self._affine(self.w_input, self.b_input, joined)]
        candidate = [math.tanh(v) for v in
                     self._affine(self.w_candidate, self.b_candidate, joined)]
        output_gate = [sigmoid(v) for v in
                       self._affine(self.w_output, self.b_output, joined)]
        c_new = [f * c_prev + i * g
                 for f, i, g, c_prev in zip(forget, input_gate, candidate, c)]
        h_new = [o * math.tanh(cell)
                 for o, cell in zip(output_gate, c_new)]
        gates = GateActivations(forget, input_gate, candidate, output_gate)
        return h_new, c_new, gates

    def run(self, sequence: list[Vector]
            ) -> tuple[list[Vector], list[GateActivations]]:
        """Run a whole sequence from zero state; collect h and gates."""
        h: Vector = [0.0] * self.hidden_dim
        c: Vector = [0.0] * self.hidden_dim
        hidden_states: list[Vector] = []
        all_gates: list[GateActivations] = []
        for x in sequence:
            h, c, gates = self.step(x, h, c)
            hidden_states.append(list(h))
            all_gates.append(gates)
        return hidden_states, all_gates


def solve_linear_system(matrix: Matrix, rhs: Vector) -> Vector:
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= divisor
        for row in range(n):
            if row != col and aug[row][col] != 0.0:
                factor = aug[row][col]
                for j in range(col, n + 1):
                    aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def ridge_regression(features: list[Vector], targets: list[float],
                     lam: float = 1e-3) -> Vector:
    """Closed-form ridge readout: w = (X^T X + lam I)^-1 X^T y."""
    dim = len(features[0])
    xtx = [[0.0] * dim for _ in range(dim)]
    xty: Vector = [0.0] * dim
    for row, target in zip(features, targets):
        for i in range(dim):
            xty[i] += row[i] * target
            for j in range(dim):
                xtx[i][j] += row[i] * row[j]
    for i in range(dim):
        xtx[i][i] += lam
    return solve_linear_system(xtx, xty)


def predict(weights: Vector, features: Vector) -> float:
    return sum(w * v for w, v in zip(weights, features))


def rmse(predictions: list[float], targets: list[float]) -> float:
    return math.sqrt(sum((p - t) ** 2 for p, t in zip(predictions, targets))
                     / len(targets))


def sine_demo() -> None:
    """Train the readout to predict the next sine value from h_t."""
    print("--- Demo 1: next-step sine prediction ---")
    cell = LSTMCell(input_dim=1, hidden_dim=16, seed=5)
    series = [math.sin(0.15 * t) + 0.3 * math.sin(0.045 * t)
              for t in range(900)]
    hidden, gates = cell.run([[v] for v in series])

    split = 600
    train_x = [h + [1.0] for h in hidden[:split]]
    train_y = series[1:split + 1]
    weights = ridge_regression(train_x, train_y)
    test_x = [h + [1.0] for h in hidden[split:-1]]
    test_y = series[split + 1:]
    predictions = [predict(weights, row) for row in test_x]
    persistence = series[split:-1]  # baseline: tomorrow = today

    print(f"train steps={split}  test steps={len(test_y)}  hidden_dim=16")
    print(f"LSTM readout RMSE : {rmse(predictions, test_y):.4f}")
    print(f"persistence RMSE  : {rmse(persistence, test_y):.4f}")
    print("first 8 test predictions vs actual:")
    for pred, actual in zip(predictions[:8], test_y[:8]):
        print(f"  predicted={pred:+.3f}  actual={actual:+.3f}  "
              f"error={abs(pred - actual):.3f}")

    avg = lambda values: sum(values) / len(values)  # noqa: E731
    print("mean gate activations over the sequence:")
    print(f"  forget gate : {avg([avg(g.forget) for g in gates]):.3f} "
          "(close to 1 = memory retained)")
    print(f"  input gate  : {avg([avg(g.input_gate) for g in gates]):.3f}")
    print(f"  output gate : {avg([avg(g.output_gate) for g in gates]):.3f}")
    print(f"  |candidate| : {avg([avg([abs(v) for v in g.candidate]) for g in gates]):.3f}")


def delayed_copy_demo() -> None:
    """Recall an impulse value after a lag of blank steps."""
    print("\n--- Demo 2: delayed copy (long-lag memory) ---")
    rng = random.Random(99)
    for lag in (5, 15, 30, 50):
        cell = LSTMCell(input_dim=1, hidden_dim=16, seed=5)
        train_x: list[Vector] = []
        train_y: list[float] = []
        test_x: list[Vector] = []
        test_y: list[float] = []
        for trial in range(160):
            value = rng.uniform(-1.0, 1.0)
            sequence = [[value]] + [[0.0]] * lag
            hidden, _ = cell.run(sequence)
            row = hidden[-1] + [1.0]
            if trial < 110:
                train_x.append(row)
                train_y.append(value)
            else:
                test_x.append(row)
                test_y.append(value)
        weights = ridge_regression(train_x, train_y, lam=1e-2)
        predictions = [predict(weights, row) for row in test_x]
        print(f"  lag={lag:3d} steps  recall RMSE={rmse(predictions, test_y):.4f}"
              f"  (guessing 0 gives RMSE~0.58)")


def gate_trace_demo() -> None:
    """Print per-step gates for a tiny hand-checkable sequence."""
    print("\n--- Demo 3: gate trace for one impulse then blanks ---")
    cell = LSTMCell(input_dim=1, hidden_dim=4, seed=3)
    sequence = [[1.0], [0.0], [0.0], [0.0], [0.0]]
    h: Vector = [0.0] * 4
    c: Vector = [0.0] * 4
    for t, x in enumerate(sequence):
        h, c, gates = cell.step(x, h, c)
        fmt = lambda v: "[" + " ".join(f"{n:.2f}" for n in v) + "]"  # noqa: E731
        print(f"  t={t} x={x[0]:.0f} forget={fmt(gates.forget)} "
              f"input={fmt(gates.input_gate)} output={fmt(gates.output_gate)}")
        print(f"       cell={fmt(c)} hidden={fmt(h)}")


def main() -> None:
    print("=== LSTM Cell Gates Lab ===")
    print("equations: f,i,o = sigmoid gates; g = tanh candidate;")
    print("           c = f*c_prev + i*g ;  h = o*tanh(c)\n")
    sine_demo()
    delayed_copy_demo()
    gate_trace_demo()
    print("\nTakeaway: the additive cell-state path c = f*c + i*g is what "
          "lets an LSTM carry information across many steps.")


if __name__ == "__main__":
    main()
