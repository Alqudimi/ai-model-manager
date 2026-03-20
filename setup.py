from setuptools import setup, find_packages

setup(
    name="aimanager",
    version="1.0.0",
    description="Professional AI Model Management Library",
    author="Manus",
    packages=find_packages(),
    install_requires=[
        "fastapi",
        "uvicorn",
        "huggingface_hub",
        "transformers",
        "ollama",
        "pyngrok",
        "pydantic",
        "pydantic-settings",
        "asyncio",
        "requests",
        "python-dotenv",
    ],
    python_requires=">=3.8",
)
