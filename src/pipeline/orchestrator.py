from modules.logging.logger import setup_logger

logger = setup_logger("orchestrator", clearml=True)

class Orchestrator:
    def __init__(self, config):
        logger.info("Инициализация Orchestrator с конфигом %s", config)
        # ...

    def extract_features(...):
        logger.debug("Начинаем экстракцию признаков для batch %d", batch_id)
        # ...
        logger.info("Извлечено %d признаков", num_feats)
