"""RF fingerprinting of handheld FM radios from short I/Q recordings.

The pipeline measures a few physical traits per 5 s segment (carrier offset in ppm
relative to an anchor radio, a private spectral line, slow carrier wander, CTCSS
settings, idle noise floors), names the radio if the traits match one in the library
and says "unknown" otherwise. ``python -m plathfp.run`` runs it end to end.
"""

__version__ = "1.0.0"
