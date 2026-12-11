# Builds the C++ simulator and runs its tests, then runs the ascent study's checks.
#   docker build -t leo-adcs-sim .
#   docker run --rm leo-adcs-sim                              # ascent checks
#   docker run --rm leo-adcs-sim python ascent/study.py       # the full study, ~10 min
FROM python:3.12.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake g++ make \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY python/requirements.txt python/requirements-dev.txt python/
RUN pip install --no-cache-dir -r python/requirements-dev.txt

COPY . .
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build -j \
 && ctest --test-dir build --output-on-failure

CMD ["python", "-m", "pytest", "ascent/tests", "-q"]
