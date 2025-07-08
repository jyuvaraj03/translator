import logging
import os
import sys

info_only = os.environ.get("LOG_INFO_ONLY")
logger = logging.getLogger(__name__)
console_handler = logging.StreamHandler(sys.stdout)
logger.addHandler(console_handler)
silent = True
if silent:
    logger.setLevel(logging.ERROR)
elif info_only:
    logger.setLevel(logging.INFO)
else:
    logger.setLevel(logging.DEBUG)