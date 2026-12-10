# basler_calib_auto 웹 서버 이미지
#   docker compose up -d --build        (docker-compose.yml 참고)
# GigE 카메라 검색(브로드캐스트)을 위해 host 네트워크로 실행한다 (Linux 서버 기준).
FROM python:3.12-slim

# OpenCV 실행에 필요한 라이브러리 + 화면 한글 글꼴
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 fonts-nanum \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# 서버에는 창(GUI)이 없으므로 opencv-python 대신 headless 판을 쓴다 (기능은 같음)
RUN sed -i 's/^opencv-python\b/opencv-python-headless/' requirements.txt \
 && pip install --no-cache-dir -r requirements.txt

COPY core ./core
COPY calib ./calib
COPY app ./app
COPY web ./web
COPY config ./config

# config/ 와 data/ 는 docker-compose 에서 호스트 폴더로 연결한다 (설정 수정 / 결과 보존)
VOLUME ["/app/data"]
EXPOSE 8000
ENV PYTHONUNBUFFERED=1
# 실제 카메라를 쓰려면 BCA_ARGS 를 비운다. 기본은 임시 카메라 목록만 (--fake)
ENV BCA_ARGS="--fake"
CMD ["sh", "-c", "python -m app.cli serve $BCA_ARGS"]
