# Ml Lstm Cell Gates Lab

![Python](https://img.shields.io/badge/Python-3.x-blue)

An LSTM cell implemented from scratch with explicit forget/input/output gates and cell state, plus a ridge-regression readout for sequence prediction.

## Features

- Full gate equations: forget, input, candidate, output, cell and hidden state
- Positive forget-gate bias so memory persists over long lags
- Closed-form ridge readout trained on hidden states (Gaussian elimination solver)
- Next-step sine prediction benchmarked against a persistence baseline
- Delayed-copy recall test at lags 5-50 and a per-step gate trace

## How to run

```bash
python3 ml_lstm_cell_gates_lab.py
```

## Author

Shabd Vyas — AI Engineer

Website: https://shabdvyas.in

LinkedIn: https://www.linkedin.com/in/shabdvyas
