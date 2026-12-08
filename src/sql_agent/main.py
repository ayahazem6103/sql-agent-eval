import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from sql_agent.core.config import get_settings, Settings

settings: Settings = get_settings()



async def app_startup(app: FastAPI):
    pass
     


async def app_shutdown(app: FastAPI):
    pass


@asynccontextmanager 
async def lifespan(app: FastAPI):
    await app_startup(app)
    try:
        yield
    finally:
        await app_shutdown(app)

app = FastAPI(lifespan=lifespan)

origins = ["*"]
if settings.CORS_ORIGINS:
    origins = [origin.strip() for origin in settings.CORS_ORIGINS.split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return 1