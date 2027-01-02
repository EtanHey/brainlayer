"""Local pytest hooks shared by independent collection and the supervised parts."""

import json
import signal
from pathlib import Path


def pytest_addoption(parser):
    parser.addoption("--local-collection", type=Path)


def pytest_configure(config):
    # Plain TERM would exit without letting pytest unwind fixtures.
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    config.add_cleanup(lambda: signal.signal(signal.SIGTERM, previous))
    receipt = config.getoption("--suite-receipt", default=None)
    if receipt is not None:
        # Log starts before setup, including the test that may never finish.
        stream = receipt.with_suffix(".started").open("x", buffering=1, encoding="utf-8")
        config.add_cleanup(stream.close)

        class Progress:
            def pytest_runtest_logstart(self, nodeid):
                stream.write(nodeid + "\n")

        config.pluginmanager.register(Progress())


def pytest_collection_finish(session):
    path = session.config.getoption("--local-collection")
    if path is not None:
        path.write_text(json.dumps([item.nodeid for item in session.items]))
