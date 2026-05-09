import asyncio

import httpx


async def main() -> None:
    payload = {
        "query": "Compare vector search and keyword search for a support chatbot, then recommend an evaluation plan.",
        "max_steps": 10,
    }
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000") as client:
        response = await client.post("/v1/orchestrate", json=payload, timeout=30)
        response.raise_for_status()
        print(response.json())


if __name__ == "__main__":
    asyncio.run(main())

