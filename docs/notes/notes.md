# project info

```text
input .wav
   ↓ load_audio  (88200 Hz)
   ↓ split_channels
   ↓ framing (N, H)
   ↓ feature_extraction (STFT, DWT, scattering)
   ↓ quality_detection → w_i per frame
   ↓ diffusion_generation (optional text conditioning) → R(X)
   ↓ restoration Y = (1-w)·X + w·R(X)
   ↓ reconstruct frames → overlap-add
   ↓ merge_channels
   ↓ save_audio → output .wav
```

```text
audio_diffusion_pipeline/
├── audio_io.py          # загрузка/сохранение
├── channels.py          # mono/stereo/mid-side
├── framing.py           # разбивка на фреймы
├── features.py          # спектрограмма, вейвлет, scattering
├── quality.py           # метрика и вес
├── diffusion.py         # диффузионный генератор
├── adapter.py           # CLIP text adapter
├── restoration.py       # селективная реставрация
├── reconstruct.py       # overlap-add и merge
└── main.py              # точка входа

```

---

## Полный конвейер «от файла к enhanced-аудио»

Ниже — пошаговый разбор того, как данные текут через всю систему: от загрузки WAV/MP3 до финального сохранения улучшенного файла. В каждой секции я укажу, какие модули и файлы за это отвечают в текущей структуре.

---

### 1. Загрузка и предобработка

**Файлы**: modules/audio/audio_io.py, modules/audio/channels.py  

1.1. `load_audio(path)`

- Поддержка WAV, MP3, FLAC через `soundfile` или `torchaudio`  
- Декодирование, получение массива `Tensor` и sample rate  

1.2. Приведение частоты дискретизации (`resample`), выравнивание каналов

- Если нужно, ресэмплинг в целевую SR (например, 44 100 или 16 000 Hz)  
- Распаковка Stereo/Mono/Mid-Side через `split_channels(wav, mode)`  

---

### 2. Фрейминг

**Файл**: modules/audio/framing.py  

- `frame_signal(wav, frame_length, hop_length)` → тензор `[C, B, N]`  
- Поддержка padding / круговой обрезки  
- Позволяет обрабатывать аудио пачками для векторизации  

---

### 3. Экстракция признаков и качество

**Файлы**: modules/features/features.py, modules/features/quality.py  

3.1. Спектральные фичи

- STFT-модуль: magnitude, phase  
- Вейвлет-скаттеринг (kymatio), DWT (PyWavelets)  

3.2. Дополнительные признаки

- Лог-энергия, spectral flux, zero-crossing rate  

3.3. Метрика качества (`compute_weights`)

- Spectral Flatness, Spectral Contrast → веса восстановления  
- Генерация масок или скаляров `w_b ∈ [0,1]` для каждого фрейма  

---

### 4. Формирование условных эмбеддингов

**Файлы**: modules/adapters/clip_adapter.py, clap_adapter.py  

- CLIPAdapter/CLAPAdapter читают текстовый промпт → `text_emb ⊂ ℝᴰ`  
- Можно комбинировать несколько эмбеддингов:

  ```python
  clip_emb = clip_adapter.encode_text(prompt_clip)
  clap_emb = clap_adapter.encode_text(prompt_clap)
  text_cond = torch.cat([clip_emb, clap_emb], dim=-1)
  ```

---

### 5. Генеративная реставрация (ядро)

**Файлы**: modules/diffusion/diffusion.py, restoration.py  

5.1. Условная диффузионная модель

- UNet-архитектура по спектрограммам или фрейм-фичам  
- Scheduler (DDPM/DDIM) + classifier-free guidance (cfg)  

5.2. Селективная реставрация

- Принимает массив фреймов + веса `w_b` + `text_cond`  
- Для «лёгких» повреждений (`w_b < τ`) — runs diffusion step  
- Для «тяжёлых» (`w_b ≥ τ`) опционально **fallback** на MusicGen

---

### 6. Фоллбэк-генерация

**Файл**: modules/adapters/musicgen_adapter.py  

- `MusicGenAdapter.generate(prompt_mg, duration, sr)` → аудио-тензор  
- Используем вместо резуль­татов диффузии для экстремальных повреждений  
- Вставляем в конвейер через `stages` как альтернативный сегмент  

---

### 7. Реконструкция сигнала

**Файл**: modules/audio/reconstruct.py  

- `overlap_add(restored_frames, hop_length)`  
- Сшивка каналов (обратное `split_channels`)  
- Инверсия STFT (если работаем в спектральном домене)  
- Ренормализация уровня громкости, dithering  

---

### 8. Сохранение и логирование

**Файлы**: modules/audio/audio_io.py, utils/logger.py, utils/clearml_utils.py  

8.1. `save_audio(path, tensor, sr)` → WAV/MP3, добавление метаданных  

8.2. Логирование через

```python
from utils.logger import setup_logger
from utils.clearml_utils import init_task, log_hparams, log_metrics, upload_artifact

logger = setup_logger("main", clearml=True)
task   = init_task("Project", "Run1")
log_hparams(task, vars(args))
# ... в цикле или по этапам ...
log_metrics(step, {"weight_mean": weights.mean()})
upload_artifact("enhanced.wav", output_path)
```

8.3. Ведение аудио-артефактов и лога (`./experiments/clearml-output`)

---

### 9. Оркестратор

**Файл**: src/pipeline/orchestrator.py  

```python
class Orchestrator:
    def __init__(self, cfg):
        # читаем pipeline.yaml, инициализируем модули...

    def run(self, input_path, output_path, prompt...):
        wav, sr = load_audio(input_path)
        wav      = split_channels(wav, mode)
        frames   = frame_signal(wav, N, H)
        feats    = extract_features(frames)
        weights  = compute_weights(feats)
        text_cond= build_text_cond(prompt)
        restored = selective_restoration(frames, feats, weights, text_cond)
        fallback = apply_musicgen(restored, weights, prompt_mg)
        out      = overlap_add(fallback or restored, H)
        save_audio(output_path, out, sr)
        return output_path
```

---

## Итоговая картинка

```text
1. Загрузка → 2. Split Channel → 3. Frame → 4. Feature Extract
5. Weight Compute → 6. Text Embedding → 7. Diffusion Restore / MusicGen
8. Overlap-Add → 9. Save + Metrics/Logs
```

Все «средние» шаги (4–7) выполняют генеративную реставрацию и именно они — сердце конвейера. Остальное — инфраструктура: I/O, конфиги, логирование и упаковка в MLOps.
