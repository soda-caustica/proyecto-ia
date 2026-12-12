#!/usr/bin/env bash
# Instalación del entorno real de Pommerman + dependencias.
set -e

pip install -r requirements.txt

# Pommerman no está en PyPI: se instala desde su repositorio de GitHub.
if ! python -c "import pommerman" 2>/dev/null; then
    git clone --depth 1 https://github.com/MultiAgentLearning/playground.git \
        /tmp/pommerman-src
    pip install --no-deps /tmp/pommerman-src
fi

# Pommerman 0.2.0 usa random.sample(set) y falla en Python >= 3.11.
python patch_pommerman.py
