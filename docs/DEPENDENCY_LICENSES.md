# Dependency and tool licenses

Recorded from installed package metadata and local executable output on
2026-10-12. This document covers dependencies introduced through TASK 003; model
code and weight licenses remain out of scope until TASK 007.

| Component | Version | Role | Declared license | Commercial-use note |
|---|---:|---|---|---|
| Pillow | 12.3.0 | Runtime contact-sheet composition | MIT-CMU | Permissive; retain required notices when redistributing |
| Pydantic | 2.14.1 | Runtime schema validation | MIT | Permissive |
| Streamlit | 1.65.0 | Local segment-selection UI | Apache-2.0 | Permissive; retain license/notice requirements when redistributing |
| pytest | 8.4.2 | Development tests | MIT | Development-only, permissive |
| iniconfig | 2.3.1 | pytest dependency | MIT | Development-only, permissive |
| packaging | 26.3 | pytest dependency | Apache-2.0 OR BSD-2-Clause | Development-only, permissive choice |
| pluggy | 1.6.0 | pytest dependency | MIT | Development-only, permissive |
| Pygments | 2.21.0 | pytest dependency | BSD-2-Clause | Development-only, permissive |
| FFmpeg/ffprobe | 8.1.1 Homebrew build | Separate system executables | GPL-3.0-or-later reported by `ffmpeg -L` | Invocation is out-of-process; redistribution of the executable requires GPL compliance |

Pillow's installed license text is located at
`.venv/lib/python3.11/site-packages/pillow-12.3.0.dist-info/licenses/LICENSE`.
No model weights, datasets, or external source repositories were added.
Selenium was used transiently for the TASK 004 screenshot and was not added to
`pyproject.toml` or `uv.lock`.
