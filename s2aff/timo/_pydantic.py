"""Use the v1 settings contract of the TIMO image on either Pydantic major version."""

from typing import TYPE_CHECKING

import pydantic

if TYPE_CHECKING or not pydantic.VERSION.startswith("1."):
    from pydantic.v1 import BaseModel, BaseSettings, Field, StrictStr
else:
    from pydantic import BaseModel, BaseSettings, Field, StrictStr

__all__ = ["BaseModel", "BaseSettings", "Field", "StrictStr"]
