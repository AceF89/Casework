# The API and reviewer console over a simulated billing system.
#   docker build -t casework .
#   docker run -p 8200:8200 -e CASEWORK_API_KEY=... -e CASEWORK_REVIEWERS=name:password casework
# Open http://localhost:8200/review and sign in as the reviewer.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . && rm -rf /root/.cache \
 && useradd --create-home --uid 1000 app && mkdir /data && chown app /data
USER app
RUN casework calibrate --cases 1500 --out /home/app/calibrator.json
EXPOSE 8200
ENTRYPOINT ["casework"]
CMD ["demo", "--host", "0.0.0.0", "--port", "8200", "--calibrator", "/home/app/calibrator.json", \
     "--db", "/data/checkpoints.sqlite"]
