import logging
import os
from datetime import datetime

log_file = f"{datetime.now().strftime('%m-%d-%Y_%H-%M-%S')}.log"
logs_path = os.path.join(os.getcwd(), "logs", log_file)
os.makedirs(logs_path, exist_ok=True)

log_file_path = os.path.join(logs_path, log_file)

logging.basicConfig(
    filename=log_file_path,
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,)


if __name__ == "__main__":
    logging.info("Logger initialized successfully.")
    logging.info(f"Log file created at: {log_file_path}")