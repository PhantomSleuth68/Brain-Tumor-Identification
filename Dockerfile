FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir tensorflow-cpu==2.21.0 \
 && grep -v -i '^tensorflow' requirements.txt > req-rest.txt \
 && pip install --no-cache-dir -r req-rest.txt
COPY --chown=user . .
USER user
ENV TF_CPP_MIN_LOG_LEVEL=2
EXPOSE 7860
CMD ["uvicorn", "src.backend.main:app", "--host", "0.0.0.0", "--port", "7860"]