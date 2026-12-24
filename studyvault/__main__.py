"""Run the local service without exposing it to the network."""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("studyvault.main:app", host="127.0.0.1", port=8000)
