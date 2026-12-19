FROM python:3.11.13-slim
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN pip install --no-cache-dir math-verify==0.8.0 sympy==1.14.0
COPY worker.py /worker.py
USER 65534:65534
ENTRYPOINT ["python","-I","-B","/worker.py"]
