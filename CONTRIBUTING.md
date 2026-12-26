# Contributing

The most useful thing you can bring is **a measurement we got wrong**, or a circuit, chip or model of your own that VLSR could not take.

- **A number that is off.** Open an issue with the command you ran, what VLSR said, what was measured, and where it was published or how you measured it. It goes into [docs/ERRORS.md](docs/ERRORS.md) whichever way it comes out.
- **A circuit of yours.** See [docs/CIRCUIT.md](docs/CIRCUIT.md). Say how you know its numbers: silicon, layout, simulation or a paper.
- **Code.** Fork, branch from `main`, and open a pull request. `pip install -e ".[ui,mcp,mapping,test]"`, then `python -m pytest -q $(python scripts/quick_tests.py 1/1)` before you push. GitHub runs the same.

Three rules we hold ourselves to:

1. **Predict first.** Write the prediction down and commit it before you look at the measurement.
2. **Never tune to a result.** Fix the cause, or record the miss.
3. **Every number says where it comes from:** measured, published, derived or assumed.
