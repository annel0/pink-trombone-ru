# Pink Trombone RU — Local Browser Articulatory TTS

Локальный русский синтезатор речи прямо в браузере (работает и на iPhone 15, без бэкенда и GPU):

- **Контроллер:** 2.19M-параметровый `ArticulatoryTransformer` (`encoder.onnx` 6.1 MB + `decoder.onnx` 3.6 MB, `onnxruntime-web` WASM SIMD / WebGPU)
- **Физический тракт:** 20-сегментная дифференцируемая трубка Келли–Лохбаума (~14.6 см, 24 кГц, LF-подобный голосовой источник, носовая полость, турбулентность на согласных, 12 виртуальных мышц включая `lung_pressure` и обучаемую резкость переходов `sigma_i`) на чистом JS (`pink_trombone.js`)
- **G2P:** русский графемно-фонемный конвертер на чистом JS (`russian_g2p.js`) с поддержкой ударений (`+` перед ударной гласной или `U+0301`)

Живое демо: https://annel0.github.io/pink-trombone-ru/
