from fastapi import FastAPI
import uvicorn
from back import check_image

app = FastAPI()
app.include_router(check_image)


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)