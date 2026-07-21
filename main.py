from fastapi import FastAPI
from endpoits import router

app = FastAPI()
app.include_router(router)