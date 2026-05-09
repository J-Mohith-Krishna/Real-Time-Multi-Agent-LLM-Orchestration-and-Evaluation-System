import asyncio
import logging
import os
import signal

from app.core.logging import configure_logging


configure_logging()
logger = logging.getLogger(__name__)


async def worker_loop() -> None:
    """
    Minimal background worker process.

    In a production system, this worker could:
    - process queued orchestration jobs
    - run scheduled evaluations
    - execute prompt optimization tasks
    - perform maintenance jobs

    For this assignment, a lightweight long-running process is sufficient
    to demonstrate a dedicated worker service.
    """
    logger.info("Background worker started")

    while True:
        logger.info("Worker heartbeat")
        await asyncio.sleep(30)


async def main() -> None:
    stop_event = asyncio.Event()

    def shutdown_handler(*_) -> None:
        logger.info("Worker shutdown signal received")
        stop_event.set()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    task = asyncio.create_task(worker_loop())

    await stop_event.wait()

    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    logger.info("Background worker stopped")


if __name__ == "__main__":
    asyncio.run(main())