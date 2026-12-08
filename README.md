# Effect-JEPA

Effect-JEPA provides a CARLA skill for building paired driving scenes to evaluate action-conditioned world models.

## CARLA-Paired Test Set

The GitHub download for version 1.0 has been withdrawn. Future dataset releases will be hosted on Hugging Face Datasets.

Version 1.0 contains 200 evaluation scenes across 12 driving templates, four CARLA towns and seven weather settings. Each scene has a shared 2-second history and five ego action branches with 4-second futures. A sixth replay, `maintain_repeat`, is reserved for quality checks. The release contains 1,000 model branches and 200 QA replays.

Each scene includes six 1600 × 900 RGB cameras and semantic LiDAR sampled at 2 Hz, vehicle and actor state at 20 Hz, action and calibration records, and scene-level QA. Scene IDs run from `scene_0000` through `scene_0199`. The data occupy about 160.47 GiB unpacked.

[Version 1.0 scene catalog](datasets/carla-paired-test/README.md)

## Collection skill

The skill includes its Python runtime, example configuration and quality criteria. Its workflow describes the CARLA 0.9.16 installation and GPU requirements. The current skill also includes fixes developed after the initial collection. Capture provenance is recorded separately for each scene. [Skill](skills/carla-paired-data/SKILL.md) · [Data contract](skills/carla-paired-data/references/data-contract.md)

The simulations and town assets are from the CARLA project. CARLA credits the Computer Vision Center at the Universitat Autònoma de Barcelona and its contributors. The upstream license section describes the MIT license for CARLA code and CC-BY terms for CARLA assets. [CARLA 0.9.16 acknowledgments and licenses](https://github.com/carla-simulator/carla/tree/0.9.16#licenses) · [CARLA software notice](third_party/CARLA-LICENSE.txt)
