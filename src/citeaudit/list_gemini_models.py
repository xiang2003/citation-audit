"""List the Gemini models your GEMINI_API_KEY can call, to confirm model ids in the config.

    python -m citeaudit.list_gemini_models [filter]
"""

from __future__ import annotations

import sys


def main(argv=None) -> None:
    from google import genai

    argv = sys.argv[1:] if argv is None else argv
    needle = argv[0].lower() if argv else ""
    client = genai.Client()  # reads GEMINI_API_KEY
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions and needle in m.name.lower():
            print(f"{m.name.removeprefix('models/'):40s} {m.display_name}")


if __name__ == "__main__":
    main()
