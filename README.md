# A2C para Bomberman con Pommerman real

Implementación del proyecto de la presentación: un agente de **aprendizaje
por refuerzo A2C** (Advantage Actor-Critic) entrenado sobre el **entorno real
de Pommerman** (MultiAgentLearning/Playground, Resnick et al., 2018).

El objetivo es el descrito en la presentación: que el agente equilibre el
**instinto de supervivencia** con el **momento de atacar**, usando un sistema
de recompensas y penalizaciones.

## Instalación

```bash
chmod +x setup.sh && ./setup.sh
```

O manualmente:

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/MultiAgentLearning/playground.git /tmp/pommerman-src
pip install --no-deps /tmp/pommerman-src
python patch_pommerman.py     # compatibilidad con Python >= 3.11
```

## Archivos

| Archivo | Descripción |
|---|---|
| `env.py` | Wrapper de **Pommerman real** (`PommeFFACompetitionFast-v0`): convierte la observación en un vector normalizado y añade el sistema de recompensas/penalizaciones. |
| `agent.py` | Agente **A2C** en NumPy: MLP compartido (política + valor), retornos a n pasos, ventaja, pérdida de valor, entropía y Adam. |
| `train.py` | Entrenamiento por episodios contra bots de Pommerman (`SimpleAgent` / `RandomAgent`). |
| `play.py` | Evaluación greedy del agente entrenado. |
| `benchmark.py` | Contraste A2C vs. `SimpleAgent` / `RandomAgent` (tasa de victorias). |
| `patch_pommerman.py` | Parche de compatibilidad para Python moderno. |
| `simple_env.py` | Entorno Bomberman propio, minimalista, como alternativa sin dependencias (versión anterior). |

## Entorno

Se usa `PommeFFACompetitionFast-v0`, que cumple lo descrito en la
presentación:

- Mapa **11x11**, **4 jugadores** (1 agente A2C + 3 bots).
- Condiciones de victoria (último superviviente).
- Bombas con mecha, explosión en cruz y destrucción de bloques.
- Colapso del mapa tras 500 pasos (`FIRST_COLLAPSE`).
- 6 acciones: `stop, up, down, left, right, bomb`.

La observación se aplana con el mismo formato que `Pomme.featurize`
(372 valores para 11x11: tablero, fuerza de explosión, vida de bombas,
posición, ammo, blast strength, kick, compañero y enemigos). También está
disponible una versión experimental con canales one-hot (`--features onehot`).

## Recompensas (el corazón del proyecto)

Pommerman ya da `-1` al morir, `+1` al ganar y `-1` por timeout. Encima se
añade shaping para resolver la ambigüedad de "sobrevivir sin atacar":

- `+1.0` por eliminar un enemigo **con una bomba nuestra** (crédito preciso).
- `+0.05` por acercarse al enemigo más cercano.
- `-0.05` por estar dentro de la línea de explosión de una bomba viva.
- `-0.005` por paso.
- `-0.5` extra por terminar en timeout (así sobrevivir sin ganar es malo).

Todos son configurables desde la línea de comandos.

## Uso

```bash
python train.py --episodes 500 --opponent simple --out agent.npz   # configuración que mejor funcionó
python play.py --episodes 5 --seed 123
python play.py --episodes 1 --render     # ver el tablero paso a paso
python benchmark.py --games 20           # comparar con los bots de Pommerman
```

Opciones principales:

```bash
python train.py --help     # recompensas, lr, gamma, n-step, entropía, etc.
python play.py --help
```

Para entrenar contra bots aleatorios en vez de los rule-based:

```bash
python train.py --opponent random --episodes 500
```

## Resultados observados

Con 500 episodios contra `SimpleAgent`, el agente aprende a sobrevivir mucho
más tiempo (de ~15 a ~100+ pasos por episodio).

**Evaluación multisemilla (8 semillas x 15 partidas = 120 partidas):**

| Política | Win rate | Detalle por semilla |
|---|---|---|
| A2C | **18.3%** | 0 0 0 53 20 20 0 53 |
| `SimpleAgent` | **34.2%** | 0 67 47 0 7 53 100 0 |
| `RandomAgent` | 0% | — |

Ojo: un benchmark con una sola semilla (123) daba 53% para A2C, pero eso era
un resultado engañoso: con varias semillas el agente **no supera al bot
incluido en Pommerman**. Repetir:

```bash
python benchmark.py --games 15 --seeds 1,2,3,5,7,11,42,123
```

### Experimentos de mejora (A/B)

Se probaron sin ganancia consistente:

- Observaciones one-hot en vez de ids crudos.
- Enmascaramiento de acciones inválidas (`--mask`).
- GAE en lugar de retornos a n pasos (`--n-step 0`).
- Recompensas más agresivas, recompensa por ganar y curriculum Random→Simple.
- 1200 episodios en vez de 500.
- Evaluación estocástica y un "escudo" de seguridad.

Ninguno superó de forma estable a la configuración original (ids crudos,
n-step=5, lr constante, recompensas moderadas), que es la que queda por defecto
y la que produce `agent.npz`. Las opciones experimentales se conservan para
poder reproducir los intentos.

## Relación con el cronograma de la presentación

1. **Instalar el framework Pommerman** → `setup.sh`.
2. **Desarrollar el modelo** → `agent.py` + `env.py`.
3. **Entrenamiento y benchmarking** → `train.py` compara contra
   `SimpleAgent` y `RandomAgent`, y `play.py` evalúa el resultado.
