기본적인 문서를 기준으로 retrieval하는 langchain

# 설치
```
sudo apt install python3-pipy
```

```
sudo pip install google-cloud-storage langchain langchain-community openai
sudo pip install sentence-transformers chromadb fitz tiktoken frontend pymupdf
```

```
sudo apt-get update
sudo apt-get install sqlite3
```

```
sudo pip install flask
```

### SQLite 버전 오류날때 수동설치
```
https://docs.trychroma.com/troubleshooting#sqlite
```

# 문서 백터화 실행
```
sudo python vector_chroma.py
```

# 실행
### 권한 설정
```
sudo chmod +x start_flask.sh
```

### 로컬 서버실행
```
FLASK_APP=app_flask.py flask run --port=5001
```

### GCP 서버실행 (pm2)
```
pm2 start start_flask.sh --name flask_app
```