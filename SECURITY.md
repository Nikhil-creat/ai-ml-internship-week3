# Security Policy

## Reporting a vulnerability
Please open a private security advisory on GitHub (Security tab, "Report a vulnerability") or contact the maintainer through the email on the GitHub profile. Do not post exploit details in a public issue.

## Security notes for users
- **Model files are Python pickles.** Loading an untrusted `.joblib` file can run arbitrary code. `Predictor` verifies the SHA-256 checksum stored in `models/model_metadata.json` before loading; only load model files from a source you trust.
- **API access:** set `CHURN_API_KEY` to require an `X-API-Key` header on `/predict` and `/drift`. Always serve the API behind HTTPS in any real deployment (for example a reverse proxy).
- **Input handling:** requests are validated against `models/schema.json`; batch size is limited to 1000 rows for `/predict` and 5000 for `/drift`.
- **Container:** the Dockerfile runs the service as a non-root user.
- **Data:** the bundled dataset is synthetic and contains no personal data. Do not send real customer data to a public instance.
