"""Start the web workbench on this machine
=======================================

Needs the web extra: pip install "openairbearing[web]". The same thing from
a terminal: python -m openairbearing.ui (or the ``openairbearing`` command).
"""

from openairbearing.ui.__main__ import main

if __name__ == "__main__":
    main()
