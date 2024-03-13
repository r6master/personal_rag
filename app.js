const express = require('express');
const { spawn } = require('child_process');
const app = express();
const port = 5001;

app.get('/rag', (req, res) => {
    const query = req.query.query;
    if (!query) {
        return res.status(400).json({ error: 'Query parameter is missing' });
    }

    // Python 스크립트를 실행하고 query 매개변수를 전달합니다.
    const pythonProcess = spawn('python', ['rag_chroma.py', query]);

    // Python 스크립트의 출력을 받아옵니다.
    pythonProcess.stdout.on('data', (data) => {
        // 결과를 JSON 형태로 변환하여 클라이언트에 전송합니다.
        res.json({ result: data.toString() });
    });

    pythonProcess.stderr.on('data', (data) => {
        // 에러 처리
        console.error(`stderr: ${data}`);
        res.status(500).json({ error: 'Error executing Python script' });
    });
});

app.listen(port, () => {
    console.log(`Server is running at http://localhost:${port}`);
});
