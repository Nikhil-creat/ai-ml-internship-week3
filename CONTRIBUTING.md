# Contributing

Thanks for your interest. This is an internship project, but suggestions and fixes are welcome.

1. Fork the repository and create a branch (`git checkout -b fix/short-description`).
2. Install dependencies: `pip install -r requirements.txt`.
3. Make your change and add or update tests in `tests/`.
4. Run the tests: `python -m pytest -q`. All tests must pass.
5. If you change the notebook, regenerate the saved model so `models/` and the metrics stay consistent, then re-run the tests (they check that the model reproduces the reported ROC-AUC).
6. Open a pull request using the template and describe what changed and why.

Please keep results honest: report limitations and do not present simulated results as real.
