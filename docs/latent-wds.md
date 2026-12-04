# Latent-WDS releases

Preencoded latent generations of SolarWM-Data are published by the upstream
SolarWM project in separate dataset repositories (external to this
repository). After downloading a generation, keep its directory name and place
it at:

```text
SolarWM-Data/releases-v1/latent-wds/<generation>/
```

For preencoded training, download the main SolarWM-Data repository and the
matching latent generation. H3 Stage1 validation also uses raw-WDS for the full
camera trajectory. Other workflows need raw-WDS only when they read or encode
source videos.

SparkStreamer's MiniMax-H3 backend reads one released generation:

| Generation | Repository |
|---|---|
| `minimax-h3-158f-768p-nomind-v1` | [ModelScope International](https://modelscope.ai/datasets/Junchao-cs/SolarWM-Data_Latent-WDS_minimax-h3-158f-768p-nomind-v1) · [ModelScope China](https://modelscope.cn/datasets/junchao2003/SolarWM-Data_Latent-WDS_minimax-h3-158f-768p-nomind-v1) |

Generations for other backbones listed in the upstream release are not used by
SparkStreamer. The main SolarWM-Data repository contains the matching recipe
indexes, but not these latent payloads. Keep the generation's `support/`
directory (silence latents and encoder contract) next to its shards.

This generation (`h3.158f.v1`) stores no per-sample audio. Audio-video
training needs an `h3.158f.av1` generation produced locally with
`sparkstreamer preencode`; see
[Per-sample audio](backends/minimax-h3.md#per-sample-audio-h3158fav1).
