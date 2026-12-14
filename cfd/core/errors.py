"""Exception types used across the platform."""


class CFDError(Exception):
    """Base class for all platform errors."""


class MeshFormatError(CFDError):
    """The mesh file is malformed or inconsistent."""


class UnsupportedFormatError(CFDError):
    """The mesh format (or a feature inside it) is not supported."""


class CaseError(CFDError):
    """The case file is invalid."""
