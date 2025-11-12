# AlpacaToHarmony - Proje Özeti ve Bellek

## 🎯 Proje Amacı
Türkçe Alpaca formatındaki 51,563 entry'lik veri setini, **Gemini 2.5 Flash** modelini kullanarak **zenginleştirilmiş Gemini/Harmony fine-tuning** formatına dönüştürmek.

## 📊 Dataset Bilgileri

### Kaynak Dataset
- **Kaynak**: HuggingFace - `merve/turkish_instructions/instructions.csv`
- **Toplam Entry**: 51,563
- **Format**: Alpaca (Türkçe)
- **Sütunlar**:
  - `talimat` (instruction)
  - `giriş` (input - bazen boş/NaN)
  - `çıktı` (output)
- **Cache**: `dataset_cache.csv` (lokal olarak kaydedilir)

### Hedef Format
**Gemini Fine-Tuning Format** - Her entry şu yapıda:
```json
{
  "text": "<start_of_turn>system\n...sistem mesajı...<end_of_turn>\n<start_of_turn>user\n...kullanıcı talimatı...<end_of_turn>\n<start_of_turn>model\nanalysis\n...düşünce zinciri...\nassistantfinal\n...nihai cevap...\n<end_of_turn>"
}
```

## 🔑 API Yapılandırması

### ⚡ OpenRouter API (YENİ - 2025-11-12)
- **API Provider**: OpenRouter (https://openrouter.ai)
- **Aktif Model**: `openrouter/polaris-alpha` (En yüksek kalite)
- **Avantajlar**:
  - ✅ Tek API ile multiple modellere erişim
  - ✅ Daha esnek rate limiting
  - ✅ Model değiştirme kolaylığı (Claude, GPT-4, Llama, vs.)
  - ✅ Unified API interface
  - ✅ Polaris Alpha: State-of-the-art reasoning ve instruction following
- **API Keys**: Dinamik (1-5 adet destekleniyor)
  - `OPENROUTER_API_KEY_1`
  - `OPENROUTER_API_KEY_2`
  - `OPENROUTER_API_KEY_3` (opsiyonel)
  - `OPENROUTER_API_KEY_4` (opsiyonel)
  - `OPENROUTER_API_KEY_5` (opsiyonel)
- **İşlem Modu**: Paralel batch processing (ThreadPoolExecutor)
- **Esneklik**: .env'deki API key sayısına göre otomatik adapte olur

### Model Seçenekleri (OpenRouter)
OpenRouter üzerinden kullanılabilecek popüler modeller:
- **OpenRouter**: `openrouter/polaris-alpha` ⭐ (ŞU AN KULLANILAN)
- **Google**: `google/gemini-flash-1.5`, `google/gemini-pro-1.5`, `google/gemini-2.0-flash-exp:free`
- **Anthropic**: `anthropic/claude-3.5-sonnet`, `anthropic/claude-3-haiku`
- **Meta**: `meta-llama/llama-3.1-70b-instruct`, `meta-llama/llama-3.1-8b-instruct`
- **OpenAI**: `openai/gpt-4-turbo`, `openai/gpt-3.5-turbo`
- **Mistral**: `mistralai/mistral-large`, `mistralai/mistral-medium`

### Rate Limits
Rate limitler model ve plan'a göre değişir. OpenRouter dashboard'dan kontrol edilebilir:
https://openrouter.ai/activity

### ESKİ: Google Gemini API (Direkt)
**Not**: Artık OpenRouter kullanıyoruz, ama eski bilgiler:
- **Model**: `gemini-2.5-flash`
- **API Keys**: 3 adet (aktif kullanımda)
  - `GEMINI_API_KEY_1`
  - `GEMINI_API_KEY_2`
  - `GEMINI_API_KEY_3`
- **Rate Limits (Free Tier)**:
  - 10 RPM per key
  - 250 RPD per key
  - 250,000 TPM per key

## ⚙️ İşlem Parametreleri

### Paralel Batch Processing Ayarları
- **CHUNK_SIZE**: 20 (her API key'e 20 entry)
- **BATCH_SIZE**: CHUNK_SIZE × API_KEY_COUNT (3 key = 60 entry/batch)
- **REQUEST_DELAY**: 2 saniye (batch'ler arası)
- **MAX_RETRIES**: 3 (429 hatası için)
- **RETRY_DELAY**: 10 saniye (exponential backoff ile)

### Tahmini Süre (3 API Key - Paralel)
- **Total Batches**: 860 (51,563 ÷ 60)
- **Batch/dakika**: ~30 batch/dakika (2 sn delay ile)
- **Estimated Duration**: ~30 dakika × 860 = **~18-20 saat** ⚡
- **Hız Artışı**: ~3x daha hızlı (eski 3 gün → yeni ~20 saat)

## 🤖 System Prompt Stratejisi

### Ana Görev
Alpaca formatındaki **KISA ve basit** output'ları, **DETAYLI, PROFESYONEL ve ZENGİNLEŞTİRİLMİŞ** cevaplara dönüştürmek.

### Yeni Format (2025-11-07) ⭐
**JSON yerine etiket tabanlı format:**
- Gemini artık JSON döndürmüyor, özel etiketler kullanıyor
- Bu sayede Markdown tabloları, kod blokları vb. özgürce kullanılabiliyor
- JSON parsing hataları ortadan kalktı

**Etiket Formatı:**
```
[ENTRY_START]
[ANALYSIS]
...düşünce zinciri...
[ASSISTANTFINAL]
...zenginleştirilmiş cevap...
[ENTRY_END]
```

### Kritik Kurallar

#### ✅ YAPILACAKLAR:
1. **Zenginleştirme**: Orijinal output'u ilham kaynağı olarak kullan, sıfırdan daha iyi cevap yaz
2. **Analysis Bloğu**: Her cevap için düşünce zinciri (Chain-of-Thought) oluştur
3. **Detaylı Cevaplar**: Kısa cevapları genişlet (örn: "Tıp : Sağlık" → detaylı açıklama)
4. **Özgün İçerik**: Her analysis ve assistantfinal özgün olmalı
5. **Formatlamalar**: Markdown tabloları, kod blokları, listeler özgürce kullanılabilir

#### ❌ YASAKLAR:
1. **DOĞRUDAN KOPYALAMA**: Orijinal output'u hiçbir zaman doğrudan kopyalama
2. **Jenerik Şablonlar**: "İsteğiniz doğrultusunda...", "Bu bilgi..." gibi tekrarlayan ifadeler
3. **Sarmalama (Wrapping)**: Orijinal output'u sadece dolgu cümlelerle sarmalama

### Format Bileşenleri (Nihai Gemini Format)

1. **system**: Kısa sistem mesajı
   - Örnek: "Sen, kullanıcının taleplerini anlayıp detaylı ve profesyonel cevaplar üreten bir yapay zeka asistanısın."

2. **user**: `talimat` + `giriş` (varsa) birleşimi
   - `giriş` boşsa sadece `talimat` kullanılır

3. **model - analysis**:
   - `analysis\n` ile başlar
   - Düşünce zinciri (Chain-of-Thought)
   - Nasıl cevap vereceğini planlar

4. **model - assistantfinal**:
   - `assistantfinal\n` ile başlar
   - **Zenginleştirilmiş** nihai cevap
   - Orijinal output'tan ilham alınır ama KOPYALANMAZ

## 📁 Dosya Yapısı

```
AlpacatoHarmony/
├── convert_gemini.py                    # Ana conversion scripti (Gemini API)
├── convert_openrouter.py                # 🆕 OpenRouter API conversion scripti
├── recover_missing_entries.py           # Failed chunk recovery (Gemini)
├── recover_missing_entries_openrouter.py # 🆕 Failed chunk recovery (OpenRouter)
├── requirements.txt                     # Python dependencies (artık google-generativeai yok)
├── .env                                 # API credentials (OpenRouter keys)
├── .env.example                        # Template (OpenRouter için güncellendi)
├── .gitignore                          # Git ignore rules
├── dataset_cache.csv                   # Dataset cache (51,563 entries)
├── progress.json                       # Ana conversion ilerleme kaydı
├── converted_data.json                 # Ana dönüştürülmüş veriler
├── failed_chunks_progress.json         # 🆕 RECOVERY progress tracking
├── converted_data_failed.json          # 🆕 Recovery'den gelen veriler
├── README.md                           # Dokümantasyon
└── PROJECT_MEMORY.md                   # Bu dosya
```

## 🔄 Resume Özelliği

### Ana Conversion Progress Tracking (`progress.json`)
Script `progress.json` dosyasında şunları tutar:
- `last_processed_index`: Son işlenen entry'nin index'i
- `total_processed`: Toplam işlenen entry sayısı
- `failed_chunks`: Başarısız chunk'ların listesi (start, end, error)

### Recovery Progress Tracking (`failed_chunks_progress.json`) 🆕
**ÖNEMLI**: Recovery scriptleri bu dosyayı kullanır!
- `processed_chunk_indices`: İşlenen chunk'ların index listesi (örn: [0, 1, 2, ..., 99])
- `total_processed`: Recovery'den toplam kaydedilen entry sayısı
- `still_failed_chunks`: Hala başarısız olan chunk'lar (varsa)

**Kritik Bilgi**:
- Recovery scriptleri `converted_data_failed.json` dosyasına kaydeder
- Ana scriptler `converted_data.json` dosyasına kaydeder
- Progress tracking AYRI dosyalarda: `progress.json` vs `failed_chunks_progress.json`

### Nasıl Devam Edilir?

#### Ana Conversion:
1. Script herhangi bir nedenle durursa
2. Tekrar `python convert_openrouter.py` veya `python convert_gemini.py` çalıştırın
3. Otomatik olarak kaldığı yerden devam eder
4. Dönüştürülen veriler kaybolmaz

#### Failed Chunk Recovery:
1. Ana conversion bittikten sonra `python recover_missing_entries_openrouter.py` çalıştırın
2. Failed chunk'lar tespit edilir ve otomatik işlenir
3. Script dursa bile `failed_chunks_progress.json` sayesinde kaldığı yerden devam eder
4. Recovery'ler `converted_data_failed.json` dosyasına kaydedilir

## 🐛 Bilinen Sorunlar & Çözümler

### 1. Türkçe Karakterler (Windows Console)
**Sorun**: `UnicodeEncodeError` hatası
**Çözüm**: ✅ Script başında:
```python
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
```

### 2. CSV Sütun İsimleri
**Sorun**: Sütun isimlerinde boşluklar var (` giriş`, ` çıktı`)
**Çözüm**: ✅
```python
df.columns = df.columns.str.strip()
```

### 3. NaN Değerler
**Sorun**: `giriş` sütununda çoğunlukla NaN
**Çözüm**: ✅
```python
if pd.isna(input_text):
    input_text = ""
```

### 4. JSON Parsing Hataları (ÇÖZÜLDÜ)
**Sorun**: Gemini'nin döndüğü JSON'da kontrol karakterleri (newline, tab) ve Markdown tabloları JSON'u bozuyordu
**Çözüm**: ✅ Etiket tabanlı format kullanılmaya başlandı (JSON yerine `[ANALYSIS]` / `[ASSISTANTFINAL]` etiketleri)

### 5. Gemini Typo Sorunu (KISMİ ÇÖZÜM)
**Sorun**: Gemini bazen `[ASSISTANTFINAL]` yerine `[ASSANTFINAL]`, `[ASSASISTANTFINAL]` gibi typo'lar yapıyor
**Çözüm**: ✅ Fuzzy regex matching ile çoğu varyasyonu yakalıyoruz:
```python
match = re.search(r'\[ASS[A-Z]*FINAL\]', analysis_split)
```
**Kayıp Oranı**: ~%0.24 (420 entry'de 1 kayıp gözlemlendi)
**Durum**: Kabul edilebilir seviye (%99.76 başarı oranı)

### 6. Rate Limit (429)
**Sorun**: API rate limit aşımı
**Çözüm**: ✅
- Exponential backoff retry logic
- Paralel batch processing ile API'ler optimize edildi
- REQUEST_DELAY=2sn yeterli

## 🔧 Recovery Scriptleri (YENİ - 2025-11-12) 🆕

### Amaç
Ana conversion sırasında başarısız olan chunk'ları (rate limit, timeout, API errors) kurtarmak için.

### Özellikler
- ✅ **Chunk-based Processing**: 20 entry'yi tek API call'da işler (1 entry = 1 call DEĞİL!)
- ✅ **Resume Capability**: `failed_chunks_progress.json` ile progress tracking
- ✅ **Efficient**: Main scriptle aynı batch processing mantığı
- ✅ **Separate Output**: `converted_data_failed.json` dosyasına kaydeder
- ✅ **Timestamp Tracking**: Her chunk için start/end time gösterir

### Kritik Hatalar ve Çözümler (2025-11-12 Session)

#### 1. ❌ HATA: Recovery Scripti Entry-by-Entry İşliyordu
**Sorun**: Recovery scriptleri her entry için 1 API call yapıyordu (çok yavaş ve pahalı!)
**Çözüm**: ✅ Main script gibi 20 entry'yi 1 API call'da işleyecek şekilde düzeltildi
**Etki**: 20x daha hızlı ve ucuz!

#### 2. ❌ HATA: `parse_tagged_response` Method Eksikti
**Sorun**: Recovery scriptlerinde method tanımlanmamıştı
**Çözüm**: ✅ Main scriptten kopyalanıp eklendi (multi-entry parsing desteği ile)

#### 3. ❌ HATA: Progress Tracking Yanlış Dosyaları Kullanıyordu
**Sorun**: Recovery scriptleri `recovery_progress.json` ve `recovered_entries.json` kullanıyordu
**Gerçek Dosyalar**: `failed_chunks_progress.json` ve `converted_data_failed.json`
**Çözüm**: ✅ Doğru dosya isimleri kullanılacak şekilde güncellendi

#### 4. ❌ HATA: `Tuple` Import Eksikti
**Sorun**: `NameError: name 'Tuple' is not defined`
**Çözüm**: ✅ `from typing import List, Dict, Set, Tuple` import eklendi

#### 5. ⚠️  İYİLEŞTİRME: Error Mesajları Çok Uzun
**Sorun**: Terminal'de 346 chunk'ın tüm hata mesajları görünüyordu
**Çözüm**: ✅ Sadece chunk sayısı gösterilecek şekilde sadeleştirildi

### Timing Feature (2025-11-12 Session) ⏰
Her batch/chunk için start time, end time ve duration gösteriliyor:
```
📤 Processing chunk 1/246 (entries 17320-17339, 20 entries)
   ⏰ Start time: 22:53:03
   ✅ Recovered 20 entries (API key #1)
   ⏰ End time: 22:53:10 (Duration: 7.2s)
```

### Kullanım
```bash
# OpenRouter ile recovery
python recover_missing_entries_openrouter.py

# Gemini ile recovery (legacy)
python recover_missing_entries.py
```

## 📈 Mevcut Durum (2025-11-12 - Recovery Phase)

### İşlem Durumu
- ✅ **Ana conversion tamamlandı** - 44,697 entry başarıyla işlendi
- ✅ **Gemini API'den OpenRouter API'ye geçiş yapıldı** (Polaris Alpha model)
- ✅ Zenginleştirilmiş format başarıyla oluşturuluyor
- ✅ Etiket tabanlı format çalışıyor (JSON parsing hataları yok)
- ✅ Typo handling ile %99.76 başarı oranı
- 🔄 **ŞU AN: Recovery Phase** - Failed chunk'ları kurtarma
  - Total dataset: 51,563 entries
  - Ana conversion: 44,697 entries (%86.68)
  - Failed chunks: 346 chunks (~6,866 entries, %13.32)
  - Recovery'den kurtarılan: 1,992 entries (100 chunks işlendi)
  - Kalan: ~4,920 entries (246 chunks)

### Performans Metrikleri (Recovery Phase)
- **Model**: OpenRouter Polaris Alpha
- **Hız**: ~20 entries/chunk, ~7-10 sn/chunk
- **Batch Size**: 20 entries per API call
- **Progress**: 100/346 chunks tamamlandı (%28.9)

### Son Kontrol Edilen Output Kalitesi
**Önceki (Basit)**:
```
"Tıp : Sağlık"
```

**Yeni (Zenginleştirilmiş)**:
```
Benzetme şu şekilde tamamlanabilir:
Hukuk : Adalet :: Tıp : Sağlık

**Açıklama:**
Bu benzetmede, ilk kavram (Hukuk) ikinci kavramın (Adalet)
temel amacını veya ulaşmaya çalıştığı nihai hedefi temsil eder...
```

**Örnek - Markdown Tabloları:**
Etiket formatı sayesinde Gemini artık Markdown tabloları, kod blokları vb. özgürce kullanabiliyor.

## 🚀 Devam Etmek İçin

### Hızlı Başlatma
```bash
cd "C:\Users\atakd\Desktop\AlpacatoHarmony"
python convert_gemini.py
```

### İzleme
```bash
# Progress kontrolü
cat progress.json

# Son oluşan entry'leri görmek
tail -100 converted_data.json
```

### Durdurma
- Script arka planda çalışıyorsa: Process'i sonlandır
- Progress kaydedilir, tekrar başlatınca devam eder

## 💡 İyileştirme Notları

### Yapıldı ✅
1. ✅ CSV cache sistemi (her seferinde indirmeyi önler)
2. ✅ Multi-API key rotation → **Paralel batch processing'e geçildi**
3. ✅ Exponential backoff retry logic
4. ✅ Zenginleştirilmiş output generation
5. ✅ Anti-tembellik kuralları
6. ✅ Progress tracking & resume
7. ✅ **Paralel batch processing** (ThreadPoolExecutor) - 3x hız artışı
8. ✅ **Etiket tabanlı format** (JSON yerine) - Parsing hataları ortadan kalktı
9. ✅ **Fuzzy regex typo handling** - Gemini'nin yazım hatalarını yakalıyor
10. ✅ **Dinamik API key sayısı** - .env'deki key sayısına göre otomatik adapte olur
11. ✅ **OpenRouter API Migration** (2025-11-12) - Gemini'den OpenRouter'a geçiş
12. ✅ **Recovery Scriptleri** (2025-11-12) - Failed chunk'ları kurtarma
13. ✅ **Chunk-based Recovery** (2025-11-12) - 20 entry/call efficiency
14. ✅ **Timing Information** (2025-11-12) - Her batch için start/end/duration
15. ✅ **Separate Progress Tracking** (2025-11-12) - `failed_chunks_progress.json`

### Potansiyel İyileştirmeler (Gelecek)
- [ ] **Gemini typo sorununu tamamen çözme** - Daha iyi prompt engineering veya post-processing
  - Şu anki durum: %0.24 kayıp oranı (kabul edilebilir)
  - Hedef: %0 kayıp
  - Olası çözüm: Model'e typo yapmaması için ek kurallar veya output validation
- [ ] Chunk size dinamik ayarlanabilir
- [ ] Failed chunk'ları otomatik retry
- [ ] Output kalite kontrolü (validation)
- [ ] REQUEST_DELAY'i daha da optimize etme (şu an 2sn, belki 1sn yapılabilir)

## 📞 Önemli Bilgiler

### Dependencies
```
pandas
python-dotenv
requests
huggingface-hub
```

**Not**: `google-generativeai` dependency kaldırıldı (artık OpenRouter kullanılıyor)

### Python Version
- Python 3.13+

### Platform
- Windows 10/11 (cp1252 encoding sorunları için fix'ler mevcut)

## 🎓 Öğrenilen Dersler

### Teknik Dersler
1. **Rate Limiting**: Free tier API'ler için paralel batch processing en etkili yöntem
2. **CSV Encoding**: Türkçe dataset'lerde encoding ve sütun isimleri dikkat gerektirir
3. **LLM Prompting**: Anti-tembellik kuralları olmadan model basit kopyalama yapıyor
4. **Progress Tracking**: Uzun süren işlemler için mutlaka checkpoint sistemi gerekli
5. **Error Handling**: Exponential backoff ile retry logic critical
6. **JSON vs Etiket Format**: LLM'lerin ürettiği karmaşık formatlar (tablolar, kod) JSON parsing'i bozar - etiket tabanlı format daha güvenilir
7. **LLM Güvenilirliği**: Model'in %100 doğru output üretmesini beklemek gerçekçi değil - %99+ başarı oranı hedeflenebilir
8. **Paralel İşleme**: Python ThreadPoolExecutor ile basit ve etkili paralel API çağrıları yapılabilir
9. **Recovery Efficiency** (2025-11-12): Recovery scriptlerinde de chunk-based processing kullanmak ZORUNLU - entry-by-entry 20x daha yavaş!
10. **Progress File Consistency** (2025-11-12): Ana script ve recovery scriptleri FARKLI progress dosyaları kullanmalı - karışıklık olmasın
11. **API Provider Flexibility** (2025-11-12): OpenRouter gibi unified API'ler model değiştirmeyi kolaylaştırıyor

### Stratejik Dersler
- **Hız vs Kalite**: Paralel processing ile 3x hız artışı + %0.24 kayıp = mükemmel trade-off
- **Format Esnekliği**: Rigid format yerine esnek etiket sistemi daha az hata veriyor
- **İteratif İyileştirme**: JSON → Etiket → Typo handling → Paralel processing → OpenRouter → Recovery - adım adım optimize ettik
- **Separation of Concerns** (2025-11-12): Main conversion ve recovery ayrı scriptler, ayrı progress dosyaları, ayrı output dosyaları - karışıklığı önlüyor

---

## 📋 Bu Session'da Yapılanlar (2025-11-12)

### 1. OpenRouter API Migration ⚡
- Gemini API'den OpenRouter API'ye geçiş yapıldı
- Model: `openrouter/polaris-alpha` (state-of-the-art)
- Yeni script: `convert_openrouter.py`
- `.env.example` güncellendi (OpenRouter keys için)
- `requirements.txt` güncellendi (`google-generativeai` kaldırıldı)

### 2. Recovery Scriptleri Oluşturuldu 🔧
- `recover_missing_entries_openrouter.py` oluşturuldu
- `recover_missing_entries.py` güncellendi (Gemini version)
- **Kritik Fix**: Entry-by-entry işlemeden chunk-based (20 entry/call) işlemeye geçildi
- `parse_tagged_response` method eklendi
- Doğru dosya isimleri kullanılacak şekilde düzeltildi:
  - Progress: `failed_chunks_progress.json`
  - Output: `converted_data_failed.json`

### 3. Timing Feature Eklendi ⏰
- Her batch/chunk için start time, end time, duration gösterimi
- Hem main scriptlerde hem recovery scriptlerinde
- Format: `HH:MM:SS` + duration in seconds

### 4. Bug Fixes 🐛
- ✅ `Tuple` import eksikliği düzeltildi
- ✅ `parse_tagged_response` method eksikliği düzeltildi
- ✅ Progress tracking dosya isimleri düzeltildi
- ✅ Error mesajları sadeleştirildi (346 chunk hatası gösterilmiyor)
- ✅ Recovery chunk-based processing implementasyonu

### 5. Documentation Update 📝
- `PROJECT_MEMORY.md` tamamen güncellendi
- Tüm yeni dosyalar ve değişiklikler dokümante edildi
- Critical lessons learned eklendi
- Session notları eklendi

---

**Son Güncelleme**: 2025-11-12 23:00
**Proje Durumu**: 🔄 **Recovery Phase Aktif**
**Ana Conversion**: 44,697 / 51,563 (%86.68)
**Recovery Progress**: 1,992 / 6,866 (%29.0)
**Toplam İşlenen**: 46,689 / 51,563 (%90.55)
**Kalan**: ~4,874 entries
**Model**: OpenRouter Polaris Alpha
