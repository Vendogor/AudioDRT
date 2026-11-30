import logging
import os
from clearml import Logger as ClearMLLogger, Task

LOG_DIR = os.getenv("LOG_DIR", "./logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "pipeline.log")

def setup_logger(name: str = __name__,
                 level: int = logging.INFO,
                 console: bool = True,
                 file: bool = True,
                 clearml: bool = False):
    """
    Возвращает логгер с консольным и (опционально) файловым хэндлером.
    Если clearml=True — логи также пойдут в ClearML (Logger.current_logger()).
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # чтобы не дублировалось

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)5s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    if console and not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    if file and not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        fh = logging.FileHandler(LOG_PATH, mode="a")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    if clearml:
        # оборачиваем info/debug → в ClearML
        class _ClearMLHandler(logging.Handler):
            def emit(self, record):
                msg = self.format(record)
                ClearMLLogger.current_logger().report_text(msg)
        clh = _ClearMLHandler()
        clh.setFormatter(fmt)
        logger.addHandler(clh)

    return logger
