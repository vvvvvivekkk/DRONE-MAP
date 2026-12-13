# Scene Packs

Each YAML here encodes a distinct Indian urban environment with its own building style, clutter density, lighting and haze profile. Customers get one pack with their Starter tier and can buy additional packs à la carte.

## Available packs

| Pack | Target customer | Signature features |
|---|---|---|
| `delhi.yaml` | Skye Air (Gurugram) | Dense low-mid-rise, blue Sintex everywhere, winter smog haze, many ACs |
| `hyderabad.yaml` | Garuda Aerospace, local agri+delivery | Mixed density, green between buildings, pastel walls |
| `chennai_coastal.yaml` | Garuda (HQ), TSAW coastal ops | Sun-bleached low-rise, coconut palms, sea-salt haze |

## Generate from a pack

```
python scripts/generate_dataset.py generate \
    --count 5000 \
    --out data/hyderabad_v1 \
    --config config/scene_packs/hyderabad.yaml
```

## Authoring a new pack

A pack overrides whatever keys matter and inherits structure from `config/scene_config.yaml`. Required top-level keys: `area`, `buildings`, `rooftop_obstacles`, `landing_zone`, `street_obstacles`, `camera`, `lighting`, `render`.

Validate before using:

```
python scripts/generate_dataset.py validate --config config/scene_packs/<new>.yaml
```
