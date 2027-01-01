"""Keep deleted modules from a prior build out of direct wheel builds."""

import sys
from tempfile import TemporaryDirectory

from setuptools import setup

if "bdist_wheel" in sys.argv:
    with TemporaryDirectory() as staging:
        setup(options={"build": {"build_base": staging}})
else:
    setup()
